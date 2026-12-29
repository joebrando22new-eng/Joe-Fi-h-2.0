; Inno Setup 6 installer script for JoeFi$h 2.0 (Authoritative Architecture A)
; Compile with: iscc tools\JoeFish_2_0_Setup.iss
; Expects:      dist\JoeFish.exe

#define AppName "JoeFi$h 2.0"
#define AppVersion "2.0.0"
#define AppPublisher "JoeFi$h"
#define AppURL "https://github.com/joebrando22new-eng/Joe-Fi-h-2.0"
#define AppExeName "JoeFish.exe"

[Setup]
AppId={{6D9B2C18-4A51-4F3D-9E27-20260401A002}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
DefaultDirName={localappdata}\JoeFish2
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=JoeFish-2.0-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\{#AppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\run.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\config\*.json"; DestDir: "{app}\config"; Flags: ignoreversion onlyifdoesntexist
Source: "..\ARCHITECTURE.md"; DestDir: "{app}\docs"; Flags: ignoreversion
Source: "..\STATISTICAL_VALIDATION.md"; DestDir: "{app}\docs"; Flags: ignoreversion
Source: "..\KNOWN_LIMITATIONS.md"; DestDir: "{app}\docs"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"
Name: "{group}\{#AppName} Diagnostics"; Filename: "{app}\{#AppExeName}"; Parameters: "--diagnostics"; WorkingDir: "{app}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
