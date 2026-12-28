; Inno Setup recipe. Run build.cmd, which prepares dist\ClearCam first.
#define Version "1.0.1"

[Setup]
AppId={{6E0B7C1D-3B1B-4C55-9C53-0D6A5C3E9A71}
AppName=ClearCam
AppVersion={#Version}
AppPublisher=Afzal
AppPublisherURL=https://github.com/afzalwasfi/clearcam
DefaultDirName={autopf}\ClearCam
DisableProgramGroupPage=yes
DisableDirPage=yes
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
SetupIconFile=..\assets\icon.ico
UninstallDisplayIcon={app}\ClearCam.exe
UninstallDisplayName=ClearCam
WizardStyle=modern
WizardSmallImageFile=wizard-small.bmp
WizardImageFile=wizard-large.bmp
Compression=lzma2/max
SolidCompression=yes
OutputDir=..\dist
OutputBaseFilename=ClearCam-Setup
VersionInfoVersion={#Version}

[Tasks]
Name: desktopicon; Description: "Add a desktop icon"
Name: autostart; Description: "Start ClearCam when I sign in to Windows"

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\ClearCam\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\ClearCam"; Filename: "{app}\ClearCam.exe"
Name: "{autodesktop}\ClearCam"; Filename: "{app}\ClearCam.exe"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: none; ValueName: "ClearCam"; Flags: uninsdeletevalue dontcreatekey

[Run]
Filename: "{app}\ClearCam.exe"; Parameters: "--start-with-windows"; Flags: runasoriginaluser; Tasks: autostart
Filename: "{app}\ClearCam.exe"; Description: "Start ClearCam"; Flags: postinstall nowait runasoriginaluser

[UninstallRun]
Filename: "{app}\ClearCam.exe"; Parameters: "--remove-camera"; RunOnceId: "RemoveCamera"

[Code]
procedure CloseClearCam;
var
  Code: Integer;
begin
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM ClearCam.exe', '', SW_HIDE, ewWaitUntilTerminated, Code);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  CloseClearCam;
  Result := '';
end;

function InitializeUninstall: Boolean;
begin
  CloseClearCam;
  Result := True;
end;

procedure CurStepChanged(Step: TSetupStep);
var
  Code: Integer;
begin
  if Step = ssPostInstall then
    if not Exec(ExpandConstant('{app}\ClearCam.exe'), '--install-camera', '', SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
      SuppressibleMsgBox('ClearCam was installed, but its camera could not be added. Try "Add ClearCam camera to Windows" in the tray menu.', mbError, MB_OK, IDOK);
end;
