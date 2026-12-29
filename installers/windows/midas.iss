; Midas-Setup.exe, for the current user and without administrator rights.
; Build: set MIDAS_VERSION=1.2.3, then ISCC /DParts=<folder made by parts.py> midas.iss
#define Version GetEnv("MIDAS_VERSION")

[Setup]
AppId={{6E0B5B1C-0C8B-4D0E-9B57-2D1F7C7A3A51}
AppName=Midas
AppVersion={#Version}
AppVerName=Midas
AppPublisher=vornicx
AppPublisherURL=https://github.com/vornicx/Midas
DefaultDirName={localappdata}\Programs\Midas
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyMemo=yes
ShowLanguageDialog=no
WizardStyle=modern
SetupIconFile={#Parts}\midas.ico
WizardImageFile=side-1.bmp,side-2.bmp
WizardSmallImageFile=corner-1.bmp,corner-2.bmp
UninstallDisplayIcon={app}\midas.ico
OutputBaseFilename=Midas-Setup
Compression=lzma2
SolidCompression=yes
CloseApplications=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"

[Messages]
en.ReadyLabel1=Midas gives your AI agents a memory, and keeps them from doing anything dangerous without asking you.
es.ReadyLabel1=Midas da memoria a tus agentes de IA y evita que hagan algo peligroso sin preguntarte.
en.ReadyLabel2b=It will download about 200 MB. Everything stays on this computer.
es.ReadyLabel2b=Se descargarán unos 200 MB. Todo se queda en este ordenador.
en.ConfirmUninstall=Uninstall %1? Your agents will stop using it. Your memories are kept in the .midas folder of your user.
es.ConfirmUninstall=¿Desinstalar %1? Tus agentes dejarán de usarlo. Tus recuerdos se conservan en la carpeta .midas de tu usuario.

[CustomMessages]
en.Working=Installing Midas
es.Working=Instalando Midas
en.Wait=It takes a minute or two.
es.Wait=Tarda uno o dos minutos.
en.Failed=Midas could not be installed. Check your internet connection, close your AI agents and try again.
es.Failed=Midas no se ha podido instalar. Comprueba tu conexión a internet, cierra tus agentes de IA y vuelve a intentarlo.
en.OpenMidas=Open Midas
es.OpenMidas=Abrir Midas
en.Left=Your agents no longer use Midas, but some of its files are in use and were left behind. Close your agents and uninstall Midas again to delete them.
es.Left=Tus agentes ya no usan Midas, pero algunos de sus archivos están en uso y no se han borrado. Cierra tus agentes y vuelve a desinstalar Midas para borrarlos.

[Files]
Source: "{#Parts}\uv.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Parts}\midas.ico"; DestDir: "{app}"; Flags: ignoreversion

[Run]
Filename: "{code:Midas}"; Parameters: "app"; Description: "{cm:OpenMidas}"; Flags: postinstall nowait runhidden skipifsilent

[Code]
var
  Progress: TOutputMarqueeProgressWizardPage;
  LastLine: String;

procedure Heard(const Line: String; const Error, FirstLine: Boolean);
begin
  if Trim(Line) <> '' then
    LastLine := Trim(Line);
  Log(Line);
  Progress.Animate;
end;

function Works(const Uv, Arguments: String): Boolean;
var
  Code: Integer;
begin
  Log('uv ' + Arguments);
  LastLine := '';
  Result := ExecAndLogOutput(Uv, Arguments, '', SW_HIDE, ewWaitUntilTerminated, Code, @Heard) and (Code = 0);
end;

{ Where uv leaves the commands; the person may have moved it. }
function Bin(const Uv: String): String;
var
  Code: Integer;
  Output: TExecOutput;
begin
  Result := ExpandConstant('{%USERPROFILE}\.local\bin');
  if ExecAndCaptureOutput(Uv, 'tool dir --bin', '', SW_HIDE, ewWaitUntilTerminated, Code, Output) and (Code = 0) then
    if GetArrayLength(Output.StdOut) > 0 then
      Result := Trim(Output.StdOut[0]);
end;

function Midas(Param: String): String;
begin
  Result := Bin(ExpandConstant('{app}\uv.exe')) + '\midas.exe';
end;

procedure InitializeWizard;
begin
  Progress := CreateOutputMarqueeProgressPage(CustomMessage('Working'), CustomMessage('Wait'));
end;

{ The download happens before anything is copied, so it can fail and be tried again without leaving a half. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Uv, What: String;
begin
  ExtractTemporaryFile('uv.exe');
  Uv := ExpandConstant('{tmp}\uv.exe');
  What := ExpandConstant('{param:SPEC|midas-memory[mcp,local]}');
  Progress.Show;
  try
    if Works(Uv, 'tool install --system-certs --no-cache --python 3.13 --upgrade --force "' + What + '"') then
      Works(Uv, 'tool update-shell')
    else
      Result := CustomMessage('Failed') + #13#10#13#10 + LastLine;
  finally
    Progress.Hide;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
begin
  if CurStep = ssPostInstall then
    Exec(Midas(''), 'app --icon', '', SW_HIDE, ewWaitUntilTerminated, Code);
end;

{ uv and the uninstaller stay when something is in use, so it can be tried again. }
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Uv: String;
  Code: Integer;
begin
  if CurUninstallStep <> usUninstall then
    Exit;
  Uv := ExpandConstant('{app}\uv.exe');
  Exec(Bin(Uv) + '\midas.exe', 'uninstall', '', SW_HIDE, ewWaitUntilTerminated, Code);
  if not (Exec(Uv, 'tool uninstall midas-memory', '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0)) then
  begin
    SuppressibleMsgBox(CustomMessage('Left'), mbInformation, MB_OK, IDOK);
    Abort;
  end;
end;
