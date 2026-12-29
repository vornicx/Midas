-- The window over install.sh. MIDAS_SILENT=1 answers for the person, to test it on a machine without one.

on inSpanish()
	try
		return (do shell script "defaults read -g AppleLanguages | sed -n 2p") contains "\"es"
	end try
	return false
end inSpanish

on engine(action)
	set worker to POSIX path of (path to me) & "Contents/Resources/install.sh"
	return do shell script "/bin/sh " & quoted form of worker & " " & action
end engine

on run
	set es to inSpanish()
	set silent to (system attribute "MIDAS_SILENT") is "1"
	if not silent then
		if engine("installed") is "yes" then
			if es then
				set {msg, bRemove, bUpdate, bOpen} to {"Midas ya está instalado en este Mac.", "Desinstalar", "Actualizar", "Abrir Midas"}
			else
				set {msg, bRemove, bUpdate, bOpen} to {"Midas is already installed on this Mac.", "Uninstall", "Update", "Open Midas"}
			end if
			set answer to button returned of (display dialog msg with title "Midas" buttons {bRemove, bUpdate, bOpen} default button bOpen with icon note)
			if answer is bOpen then
				engine("open")
				return
			else if answer is bRemove then
				removeMidas(es)
				return
			end if
		else
			if es then
				set {msg, bGo, bNo} to {"Midas da memoria a tus agentes de IA y evita que hagan algo peligroso sin preguntarte." & return & return & "Se descargarán unos 200 MB. Todo se queda en este Mac.", "Instalar", "Cancelar"}
			else
				set {msg, bGo, bNo} to {"Midas gives your AI agents a memory, and keeps them from doing anything dangerous without asking you." & return & return & "It will download about 200 MB. Everything stays on this Mac.", "Install", "Cancel"}
			end if
			display dialog msg with title "Midas" buttons {bNo, bGo} default button bGo cancel button bNo with icon note
		end if
	end if

	set progress total steps to -1
	if es then
		set progress description to "Instalando Midas…"
		set progress additional description to "Tarda uno o dos minutos."
	else
		set progress description to "Installing Midas…"
		set progress additional description to "It takes a minute or two."
	end if
	engine("begin")
	set outcome to "working"
	repeat while outcome is "working"
		delay 0.5
		set outcome to engine("state")
	end repeat
	if outcome is "done" then
		engine("open")
	else if silent then
		error "The installation failed"
	else if es then
		display dialog "Midas no se ha podido instalar. Comprueba tu conexión a internet y vuelve a intentarlo." & return & return & "Los detalles están en ~/.midas/install.log" with title "Midas" buttons {"Cerrar"} default button 1 with icon caution
	else
		display dialog "Midas could not be installed. Check your internet connection and try again." & return & return & "The details are in ~/.midas/install.log" with title "Midas" buttons {"Close"} default button 1 with icon caution
	end if
end run

on removeMidas(es)
	try
		engine("remove")
		if es then
			set msg to "Midas se ha desinstalado y tus agentes ya no lo usan. Tus recuerdos siguen guardados en ~/.midas"
		else
			set msg to "Midas has been uninstalled and your agents no longer use it. Your memories are kept in ~/.midas"
		end if
	on error detail
		if es then
			set msg to "No se ha podido desinstalar del todo: " & detail
		else
			set msg to "It could not be uninstalled completely: " & detail
		end if
	end try
	display dialog msg with title "Midas" buttons {"OK"} default button 1 with icon note
end removeMidas
