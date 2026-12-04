; Inno Setup 6 script for JoeFi$h (Golden Toad Jackpot Agent)
; Compile with: iscc joefish\installer\JoeFish_Setup.iss
; Expects:      joefish\dist\JoeFish-Agent.exe

#define AppName "JoeFi$h"
#define AppVersion "2.0.0"
#define AppPublisher "JoeFi$h"
#define AppURL "https://github.com/joebrando22new-eng/Joe-Fi-h-2.0"
#define AppExeName "JoeFish-Agent.exe"

[Setup]
AppId={{8E74A2E3-1D6B-4C7A-9B0F-7C64E2C19A41}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
DefaultDirName={localappdata}\JoeFish
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=JoeFish-Setup-x64
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "installtesseract"; Description: "Install Tesseract OCR via winget (if not already installed)"; GroupDescription: "Runtime Dependencies"
Name: "installchromium"; Description: "Install Playwright Chromium browser (required for browser adapter)"; GroupDescription: "Runtime Dependencies"

[Files]
Source: "..\dist\{#AppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\.env.example"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\config.yaml"; DestDir: "{app}"; Flags: onlyifdoesntexist
Source: "..\profiles\*"; DestDir: "{app}\profiles"; Flags: ignoreversion recursesubdirs createallsubdirs onlyifdoesntexist
Source: "..\tables\*"; DestDir: "{app}\tables"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\digits\*"; DestDir: "{app}\digits"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\values\*"; DestDir: "{app}\values"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ui\*"; DestDir: "{app}\ui"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "post_install.ps1"; DestDir: "{app}\installer"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\post_install.ps1"" -InstallTesseract"; StatusMsg: "Checking / installing Tesseract OCR..."; Flags: runhidden waituntilterminated; Tasks: installtesseract
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\post_install.ps1"" -InstallChromium"; StatusMsg: "Installing Playwright Chromium browser..."; Flags: runhidden waituntilterminated; Tasks: installchromium
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
