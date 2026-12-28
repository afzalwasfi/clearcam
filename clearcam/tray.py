"""The tray icon, its menu, and the small windows it opens."""

import ctypes
import gc
import logging
import queue
import threading
import time
import tkinter as tk
from ctypes import wintypes
from tkinter import filedialog, messagebox

import cv2
import pystray
from PIL import Image
from pystray import Menu, MenuItem
from pystray._util import win32

from . import backgrounds, config

NAME = "ClearCam"
PREVIEW_SIZE = (640, 360)
PREVIEW_INTERVAL_MS = 100
_SMALL_ICON = 49  # SM_CXSMICON

_log = logging.getLogger(__name__)


class _Icon(pystray.Icon):
    """pystray's icon, with a menu rebuilt on each opening and sharp drawing.

    Rebuilding only on the tray's own thread, just before the menu shows, means
    a status change can never destroy the menu while the user has it open.
    """

    _menu_handle = None

    def _update_menu(self):
        pass

    def _on_notify(self, wparam, lparam):
        if lparam == win32.WM_RBUTTONUP:
            super()._update_menu()
        return super()._on_notify(wparam, lparam)

    def _assert_icon_handle(self):
        """Load the drawing made for the tray's exact size, not a shrunk one."""
        if not self._icon_handle:
            size = ctypes.windll.user32.GetSystemMetrics(_SMALL_ICON)
            self._icon_handle = win32.LoadImage(
                None, self.icon.filename, win32.IMAGE_ICON, size, size, win32.LR_LOADFROMFILE)


def _dismiss_dialogs(thread_id: int) -> None:
    """Cancel a file picker or message left open, as its close button would."""
    user32 = ctypes.windll.user32

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(window, _):
        name = ctypes.create_unicode_buffer(16)
        user32.GetClassNameW(wintypes.HWND(window), name, 16)
        if name.value == "#32770":  # the class of every standard dialog
            user32.PostMessageW(wintypes.HWND(window), 0x0010, 0, 0)  # WM_CLOSE
        return True

    user32.EnumThreadWindows(thread_id, visit, 0)


class _Windows:
    """Runs every tkinter window on one thread, which sleeps when none is open.

    Tcl crashes if its objects are used, or even freed, on another thread. So
    each root is made, used and freed here, and other threads only send jobs.
    """

    def __init__(self, app):
        self._app = app
        self._jobs = queue.Queue()
        self._thread = None
        self._preview = None
        self._in_job = False
        self._closing = False

    def run(self, job) -> None:
        """Call job(root) on the window thread. Works from any thread."""
        self._jobs.put(job)
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="windows", daemon=True)
            self._thread.start()

    def close(self) -> None:
        """Close whatever is open and wait briefly for the thread to finish."""
        self._closing = True
        self._jobs.put(None)
        deadline = time.monotonic() + 5
        while self._thread and self._thread.is_alive() and time.monotonic() < deadline:
            _dismiss_dialogs(self._thread.native_id)
            self._thread.join(0.2)

    def _loop(self) -> None:
        while not self._closing:
            job = self._jobs.get()
            if job is not None and not self._closing:
                self._with_root(job)

    def _with_root(self, job) -> None:
        root = tk.Tk(className=NAME)
        try:
            root.withdraw()
            root.title(NAME)
            root.iconbitmap(default=str(backgrounds.assets_dir() / "icon.ico"))
            job(root)
        except Exception:
            _log.exception("A window failed")
        finally:
            root.destroy()
            gc.collect()  # free leftovers here, before another thread's collector can

    def _run_waiting_job(self, root) -> None:
        """While the preview is open, run other jobs on top of it."""
        if self._in_job:  # a file picker keeps the preview's timer running
            return
        try:
            job = self._jobs.get_nowait()
        except queue.Empty:
            return
        self._in_job = True
        try:
            if job is not None:
                job(root)
        except Exception:
            _log.exception("A window failed")
        finally:
            self._in_job = False

    def show_preview(self, root) -> None:
        """Show what others see, until the window is closed."""
        if self._preview is not None:
            self._preview.deiconify()
            self._preview.lift()
            self._preview.focus_force()
            return
        scale = max(1.0, root.winfo_fpixels("1i") / 96)
        width, height = (round(side * scale) for side in PREVIEW_SIZE)
        dark, light = "#16191d", "#d5dae0"
        root.title(f"{NAME} preview")
        root.configure(bg=dark)
        root.resizable(False, False)
        photo = tk.PhotoImage(master=root, width=width, height=height)
        picture = tk.Label(root, image=photo, bg=dark, fg=light, bd=0, compound="center",
                           font=("Segoe UI", 11))
        picture.pack()
        caption = tk.Label(root, bg=dark, fg=light, font=("Segoe UI", 9), anchor="w",
                           wraplength=width - round(24 * scale), justify="left")
        caption.pack(fill="x", padx=round(12 * scale), pady=round(8 * scale))

        timer = None

        def tick():
            nonlocal timer
            if self._closing:
                root.quit()
                return
            try:
                frame = self._app.preview_frame()
                if frame is None:
                    picture.configure(text="Starting your camera...")
                else:
                    small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                    pixels = cv2.cvtColor(small, cv2.COLOR_RGBA2RGB).tobytes()
                    photo.configure(data=b"P6 %d %d 255\n" % (width, height) + pixels)
                    picture.configure(text="")
                caption.configure(text=f"This is what others see.  {self._app.status()}")
            except Exception:
                _log.exception("The preview could not show a frame")
            finally:
                timer = root.after(PREVIEW_INTERVAL_MS, tick)
            self._run_waiting_job(root)

        root.protocol("WM_DELETE_WINDOW", root.quit)
        root.bind("<Escape>", lambda event: root.quit())
        root.update_idletasks()
        left = (root.winfo_screenwidth() - root.winfo_reqwidth()) // 2
        top = (root.winfo_screenheight() - root.winfo_reqheight()) // 3
        root.geometry(f"+{left}+{top}")
        root.deiconify()
        root.lift()
        root.focus_force()
        self._preview = root
        try:
            self._app.set_preview(True)
            timer = root.after(0, tick)  # from inside the loop, so that tick can end it
            root.mainloop()
        finally:
            self._preview = None
            if timer:
                root.after_cancel(timer)
            self._app.set_preview(False)


class Tray:
    """Joins the app, its tray icon and its windows."""

    def __init__(self, app):
        self.app = app
        self._windows = _Windows(app)
        self._changing = threading.Lock()
        self._driver_busy = ""
        self._stopping = False
        folder = backgrounds.assets_dir()
        self._pictures = {True: Image.open(folder / "tray.ico"),
                          False: Image.open(folder / "tray-off.ico")}
        self.icon = _Icon(NAME, self._pictures[bool(app.camera_installed())],
                          self._tooltip(), Menu(self.menu_items))

    def run(self) -> None:
        self.app.on_status_change = self.refresh
        self.icon.run(self._started)

    def _started(self, icon) -> None:
        icon.visible = True
        self.refresh()

    # What the icon shows

    def _tooltip(self) -> str:
        return f"{NAME}\n{self.app.status()}"[:127]  # Windows allows 127

    def refresh(self) -> None:
        """Show the current status. Works from any thread."""
        if self._stopping:
            return
        title = self._tooltip()
        if title != self.icon.title:
            self.icon.title = title
        picture = self._pictures[bool(self.app.camera_installed())]
        if picture is not self.icon.icon:
            self.icon.icon = picture

    def _notify(self, message: str) -> None:
        if not self._stopping:
            self.icon.notify(message[:255], NAME)

    # The menu

    def menu_items(self):
        """The menu as it should look right now."""
        settings, installed = self.app.config, bool(self.app.camera_installed())
        yield _item(self.app.status(), enabled=False)
        yield Menu.SEPARATOR
        if not installed:
            yield _item(self._driver_busy or "Add ClearCam camera to Windows...",
                        self._change_driver, True, enabled=not self._driver_busy)
            yield Menu.SEPARATOR
        yield MenuItem("Background", Menu(*self._background_items()))
        yield _item("Add your own background...", self._windows.run, self._add_background)
        custom = backgrounds.list_custom()
        if custom:
            yield MenuItem("Remove a custom background", Menu(
                *(_item(label, self._remove_background, path) for label, path in custom)))
        yield Menu.SEPARATOR
        yield _item("Improve picture quality", self._toggle_enhance, checked=settings.enhance)
        yield _item("Preview...", self._windows.run, self._windows.show_preview, default=True)
        yield Menu.SEPARATOR
        yield _item("Start with Windows", self._toggle_autostart, checked=config.is_autostart())
        if installed:
            yield _item(self._driver_busy or "Remove camera from Windows",
                        self._change_driver, False, enabled=not self._driver_busy)
        yield _item("Quit", self._quit)

    def _background_items(self):
        settings = self.app.config
        chosen = backgrounds.find(settings.background) if settings.mode == "image" else None
        for group in (backgrounds.list_builtin(), backgrounds.list_custom()):
            for label, path in group:
                yield _item(label, self._change, {"mode": "image", "background": path.name},
                            checked=path == chosen, radio=True)
            if group:
                yield Menu.SEPARATOR
        yield _item("Blur my background", self._change, {"mode": "blur"},
                    checked=settings.mode == "blur", radio=True)
        yield _item("Keep my real background", self._change, {"mode": "off"},
                    checked=settings.mode == "off", radio=True)

    # What the menu does

    def _change(self, values: dict) -> None:
        with self._changing:
            for name, value in values.items():
                setattr(self.app.config, name, value)
            self.app.apply()

    def _toggle_enhance(self) -> None:
        self._change({"enhance": not self.app.config.enhance})

    def _toggle_autostart(self) -> None:
        try:
            config.set_autostart(not config.is_autostart(), self.app.autostart_command)
        except OSError as error:
            self._notify(f"Windows did not allow this change. {error}")

    def _add_background(self, root) -> None:
        """Runs on the window thread."""
        root.attributes("-topmost", True)  # or the picker can open behind other windows
        try:
            path = filedialog.askopenfilename(
                parent=root, title="Choose a background picture",
                filetypes=[("Pictures", " ".join("*" + e for e in backgrounds.EXTENSIONS)),
                           ("All files", "*.*")])
            if not path or self._stopping:
                return
            try:
                added = backgrounds.add_custom(path)
            except (OSError, ValueError) as error:
                messagebox.showerror(NAME, str(error), parent=root)
                return
        finally:
            root.attributes("-topmost", False)
        self._change({"mode": "image", "background": added.name})

    def _remove_background(self, path) -> None:
        try:
            backgrounds.remove_custom(path)
        except (OSError, ValueError) as error:
            self._notify(f"{path.stem} could not be removed. {error}")
            return
        if self.app.config.background.lower() == path.name.lower():
            self._change({"background": config.DEFAULT_BACKGROUND})

    def _change_driver(self, install: bool) -> None:
        """Add or remove the camera without freezing the tray."""
        if self._driver_busy:
            return
        self._driver_busy = "Adding the camera..." if install else "Removing the camera..."
        threading.Thread(target=self._driver_worker, args=(install,), daemon=True).start()

    def _driver_worker(self, install: bool) -> None:
        problem = ""
        try:
            (self.app.install_camera if install else self.app.remove_camera)()
        except Exception as error:
            _log.exception("Changing the camera failed")
            problem = f" {error}"
        finally:
            self._driver_busy = ""
        done = bool(self.app.camera_installed()) == install
        if install:
            message = ("Camera added. Choose ClearCam as your camera in Zoom or Google Meet."
                       if done else "The camera was not added." + problem)
        else:
            message = "Camera removed." if done else "The camera was not removed." + problem
        self.refresh()
        self._notify(message)

    def _quit(self) -> None:
        self._stopping = True
        try:
            self._windows.close()
            self.app.quit()
        finally:
            self.icon.stop()


def _item(text, action=None, *args, checked=None, **options) -> MenuItem:
    """A menu item that calls action(*args). `checked` is None for no check mark."""
    text = text.replace("&", "&&")  # a single & would underline the next letter
    if len(text) > 80:
        text = text[:79] + "\u2026"
    return MenuItem(text, (lambda icon, item: action(*args)) if action else None,
                    checked=None if checked is None else (lambda item: checked), **options)


def run_tray(app) -> None:
    """Show the tray icon and block until the user quits."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text and icon
    except (AttributeError, OSError):
        pass
    Tray(app).run()
