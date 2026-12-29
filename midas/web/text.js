'use strict';
// Every word of the app, in both languages. {x} is filled in by t().
const TEXT = {
  es: {
    home: 'Inicio', memory: 'Memoria', guard: 'Protección', undo: 'Recuperar', settings: 'Ajustes', skip: 'Ir al contenido',

    setup_title: 'Pon Midas en marcha',
    setup_text: 'Tus agentes de IA recordarán lo que les cuentas, y no harán nada peligroso sin preguntarte. Todo se queda en este ordenador.',
    setup_agents: 'Tus agentes', setup_agents_text: 'Estos son los que he encontrado aquí.',
    setup_none: 'No he encontrado ningún agente en este ordenador',
    setup_none_text: 'Instala uno, como Claude Code, Codex, Cursor o Gemini CLI, y vuelve a abrir Midas.',
    setup_go: 'Activar Midas', setup_done: 'Midas está activado',
    setup_restart: 'Cierra y vuelve a abrir tus agentes para que empiecen a usarlo.',
    codex_trust: 'Codex te pedirá una vez que aceptes la protección. Si no lo hace, escribe /hooks dentro de Codex.',

    ok_title: 'Midas está funcionando', attention_title: 'Midas necesita tu atención',
    with: 'Conectado a {x}.', guard_on: 'Protección activada.', guard_off: 'Protección apagada.', and: 'y',
    memories_n: 'recuerdos', memories_1: 'recuerdo', rules_n: 'reglas', rules_1: 'regla', copies_n: 'cosas que puedes recuperar', copies_1: 'cosa que puedes recuperar',
    new_week: '{n} esta semana',

    p_no_agents: 'Ningún agente usa Midas todavía', p_no_agents_text: 'Conecta uno para que empiece a recordar.',
    p_not_on_path: 'Tus agentes no encuentran Midas', p_not_on_path_text: 'Falta el programa midas-mcp. Vuelve a instalar Midas y abre de nuevo la app.',
    p_split: 'Tus agentes no comparten la misma memoria', p_split_text: 'Desconecta y conecta otra vez los que no coinciden: {x}',
    p_old_model: 'Tu memoria puede buscar mejor', p_old_model_text: 'Hay un buscador nuevo que encuentra más, sobre todo en español. Tus recuerdos no cambian.',
    p_old_model_go: 'Mejorar', p_update: 'Hay una versión nueva: {x}', p_update_text: 'Tarda un minuto y no toca tu memoria.', p_update_go: 'Actualizar',
    see_agents: 'Ver agentes',

    guard_switch: 'Protección', guard_switch_text: 'Midas revisa cada comando antes de que se ejecute. Bloquea lo que prohíben tus reglas y pregunta si algo se puede perder.',
    capture_switch: 'Recordar lo que escribo', capture_switch_text: 'Guarda lo importante de tus mensajes. Funciona en Claude Code, Codex y Cursor.',
    capture_none: 'Conecta Claude Code, Codex o Cursor para usarlo.', guard_none: 'Conecta Claude Code, Codex, Cursor o Gemini CLI, o instala Copilot CLI, para usarla.',
    agents: 'Agentes', agents_text: 'Los conectados comparten tu memoria.', connect_x: 'Conectar {x}', only_guard: 'Solo protección', only_memory: 'Conectado. Solo memoria: Midas aún no puede revisar sus comandos.', understood: 'Entendido',
    protected: 'Protegido', not_protected: 'Sin protección', not_connected: 'Sin conectar', more_agents: 'Otros agentes compatibles', connected: 'Conectado',
    last_alerts: 'Últimos avisos', no_alerts: 'Midas aún no ha tenido que parar nada.', see_all: 'Ver todos',
    restart_x: 'Hecho. Cierra y vuelve a abrir {x} para que tenga efecto.', restart_all: 'Hecho. Cierra y vuelve a abrir tus agentes para que tenga efecto.',

    memory_text: 'Lo que tus agentes saben de ti y de tus proyectos. Puedes corregirlo o borrarlo.',
    search: 'Buscar en tu memoria', add: 'Añadir', all: 'Todo', all_projects: 'Todos los proyectos', project: 'Proyecto',
    k_fact: 'Dato', k_preference: 'Preferencia', k_constraint: 'Regla', k_chat: 'Conversación', k_commitment: 'Pendiente', k_mission: 'Objetivo', k_note: 'Nota',
    ks_fact: 'Datos', ks_preference: 'Preferencias', ks_constraint: 'Reglas', ks_chat: 'Conversaciones', ks_commitment: 'Pendientes', ks_note: 'Notas', ks_mission: 'Objetivos',
    tab_all: 'Recuerdos', tab_conflicts: 'Se contradicen', tab_pending: 'Pendientes',
    confirmed: 'Confirmado por ti', edit: 'Corregir', remove: 'Borrar', past: 'Historial', more: 'Ver más', show_all_text: 'Leer entero',
    today: 'Hoy', yesterday: 'Ayer', this_week: 'Esta semana', this_month: 'Este mes', older: 'Antes',
    no_memories: 'Todavía no hay recuerdos', no_memories_text: 'Aparecerán aquí según hables con tus agentes. También puedes añadir uno tú.',
    no_results: 'Nada coincide con «{x}»', no_results_text: 'Prueba con otras palabras.', no_filtered: 'No hay nada con estos filtros', related: 'También puede interesarte', no_exact: 'Nada lo dice con esas palabras, pero esto se le parece',
    model_loading: 'Preparando la búsqueda por significado…', model_missing: 'Ahora busco solo palabras exactas. Para buscar por significado hay que descargar el buscador (unos 430 MB, una sola vez).', model_get: 'Descargar',
    model_failed: 'No he podido cargar el buscador. Comprueba tu conexión.', try_again: 'Reintentar',
    add_title: 'Añadir un recuerdo', add_hint: 'Por ejemplo: trabajo con facturas en Madrid, en horario de mañana', save: 'Guardar', cancel: 'Cancelar', saved: 'Guardado',
    saving_slow: 'Guardando… la primera vez puede tardar', edit_title: 'Corregir', edit_text: 'Lo anterior queda en el historial.', removed: 'Borrado',
    remove_title: '¿Borrar esto para siempre?', remove_text: 'Tus agentes dejarán de saberlo. No se puede recuperar.', kind: 'Qué es',
    conflicts_text: 'Dos recuerdos dicen cosas distintas. Elige el que vale; el otro queda en su historial.', keep_this: 'Vale este', no_conflicts: 'Nada se contradice',
    pending_text: 'Cosas que se quedaron por hacer.', close_it: 'Ya está hecho', no_pending: 'No hay nada pendiente', closed: 'Marcado como hecho',

    guard_text: 'Qué no pueden hacer tus agentes, y qué deben preguntarte antes.',
    mode: 'Nivel de protección', m_off: 'Apagada', m_standard: 'Normal', m_strict: 'Estricta',
    m_off_text: 'Midas no revisa los comandos.', m_standard_text: 'Bloquea lo que prohíben tus reglas y pregunta si algo se puede perder. Si Midas fallara, tus agentes seguirían trabajando.',
    m_strict_text: 'Igual que la normal, pero si Midas no puede responder, el comando no se ejecuta. En Gemini CLI funciona como la normal.',
    rules: 'Tus reglas', rules_text: 'Escríbelas como se las dirías a una persona.', rule_hint: 'Por ejemplo: nunca subas nada a producción sin preguntarme',
    e_blocks: 'Lo bloqueará', e_asks: 'Te preguntará antes', e_advice: 'No sé comprobarlo en los comandos. Tus agentes la leerán, pero nada les obliga. Prueba a empezar por «nunca» y decir la acción.',
    e_about: 'Bloqueará los comandos que mencionen: {x}', r_blocks: 'Bloquea', r_asks: 'Pregunta', r_advice: 'Solo consejo', add_rule: 'Añadir regla', rule_saved: 'Regla guardada',
    everywhere: 'En todas partes', where: 'Dónde se aplica', passing: 'Lo dijiste al pasar',
    no_rules: 'Aún no tienes reglas. Prueba con una de estas:',
    s_1: 'Nunca hagas push --force a main', s_2: 'Nunca publiques nada sin preguntarme', s_3: 'Nunca borres tablas de la base de datos', s_4: 'Nunca subas archivos .env a git',
    rule_remove: '¿Quitar esta regla?', rule_remove_text: 'Midas dejará de aplicarla desde ahora.', take_off: 'Quitar', rule_removed: 'Regla quitada',
    test: 'Probar un comando', test_text: 'Mira qué haría Midas. No se ejecuta nada.', test_hint: 'git push --force origin main', test_go: 'Probar',
    t_deny: 'Lo bloquearía', t_ask: 'Te preguntaría antes', t_pass: 'Lo dejaría pasar',
    exceptions: 'Tus excepciones', exceptions_text: 'Comandos que pasan siempre, o por los que quieres que te pregunte siempre. Tus reglas siguen mandando. Usa * para «cualquier cosa».', exception_hint: 'docker compose down*', only_in: 'solo en {x}',
    allow: 'Permitir', consult: 'Preguntarme', allow_always: 'Permitirlo siempre', ask_always: 'Preguntarme siempre', x_passes: 'Pasa', x_asks: 'Pregunta', asks_saved: 'Midas te preguntará antes',
    no_more: 'No preguntar más', no_more_done: 'Midas ya no preguntará por ese comando en esa carpeta', settled: 'Ya no pregunta', log: 'Registro', d_deny: 'Bloqueado', d_ask: 'Preguntó',

    undo_text: 'Midas guarda una copia de lo que un comando está a punto de borrar. Dura {n} días.', undo_off: 'Las copias están apagadas (MIDAS_GUARD_UNDO_DAYS es 0).',
    no_undo: 'No hay nada que recuperar', no_undo_text: 'Con la protección encendida, aquí aparecerá lo que tus agentes borren.',
    restore: 'Recuperar', restored: 'Recuperado: {x}', restored_none: 'Todo sigue en su sitio, no hacía falta.', restore_failed: 'No se ha podido recuperar: {x}',
    files_n: '{n} archivos', files_1: '1 archivo', ref_branch: 'rama {x}', ref_stash: 'cambios apartados', ref_commit: 'commits', and_more: 'y {n} más',
    restore_title: '¿Recuperar esto?', restore_text: 'Volverá a su sitio. Si algo ha cambiado desde entonces, Midas guarda antes una copia de lo que hay ahora.',

    settings_text: 'Todo lo que se puede cambiar en Midas.', share: 'Separar la memoria por proyecto', share_text: 'Apagado, todos tus proyectos comparten una sola memoria. Encendido, cada proyecto tiene la suya.',
    share_title: '¿Cambiar cómo se reparte la memoria?', share_on: 'Cada proyecto empezará con su propia memoria. Lo que ya está guardado no se borra, pero los agentes no lo verán dentro de un proyecto.', share_off: 'Todos los proyectos usarán la memoria común. Lo que se guardó por separado no se borra.', change: 'Cambiar',
    searcher: 'Buscador', searcher_ready: 'Descargado y listo.', searcher_missing: 'Sin descargar. Se baja solo la primera vez que un agente lo use.', get_now: 'Descargar ahora', searcher_old: 'Hay uno mejor.', searcher_words: 'Busca por palabras, sin modelo.',
    backup: 'Copia de seguridad', backup_text: 'Un archivo con toda tu memoria, para guardarlo o llevarlo a otro ordenador.', download: 'Descargar copia', bring: 'Importar', bring_text: 'Una copia de Midas o un archivo de instrucciones, como CLAUDE.md.', imported_n: '{n} recuerdos nuevos', imported_1: '1 recuerdo nuevo', imported_0: 'Ya lo tenías todo',
    app: 'La app', icon: 'Icono de Midas', icon_text: 'Para abrirlo como cualquier otro programa, desde el menú de aplicaciones.', icon_on: 'Listo. Busca «Midas» en tus aplicaciones.', icon_off: 'Icono quitado',
    language: 'Idioma', theme: 'Aspecto', th_auto: 'Automático', th_light: 'Claro', th_dark: 'Oscuro',
    version: 'Versión {x}', check: 'Buscar actualizaciones', up_to_date: 'Tienes la última versión', no_check: 'No he podido comprobarlo. ¿Hay conexión?',
    advanced: 'Avanzado', file: 'Tu memoria está en', integrity: 'Registro de cambios', integrity_ok: 'Íntegro: {n} cambios, ninguno alterado', integrity_bad: 'Alguien ha modificado el registro (desde el cambio {n})',
    technical: 'Explorador técnico', technical_text: 'Procedencia, historial y auditoría de cada recuerdo. En inglés.', open: 'Abrir',
    disconnect_all: 'Quitar Midas de mis agentes', disconnect_text: 'Los desconecta y apaga la protección. Tu memoria no se borra.', disconnect_title: '¿Quitar Midas de todos tus agentes?', disconnect: 'Quitar', disconnected: 'Midas ya no está en tus agentes',

    job_download: 'Descargando el buscador… puede tardar unos minutos. Ya puedes usar tus agentes.', job_download_done: 'Buscador listo.',
    job_reindex: 'Mejorando la búsqueda…', job_reindex_start: 'Descargando el buscador nuevo… puede tardar unos minutos', job_reindex_done: 'Búsqueda mejorada. Cierra y vuelve a abrir tus agentes.', job_update: 'Actualizando Midas…', job_update_done: 'Midas se ha actualizado. Los agentes abiertos siguen con la versión anterior hasta que los cierres y los vuelvas a abrir.',
    job_failed: 'No ha salido bien: {x}', update_failed: 'No se ha podido actualizar. Cierra tus agentes y escribe en un terminal: midas update',
    closed_title: 'Midas se ha cerrado', closed_text: 'Se cierra solo cuando no lo usas. Tus agentes siguen protegidos y con su memoria. Ábrelo otra vez desde su icono o escribiendo midas en un terminal.', reload: 'Volver a intentar',
    error: 'No ha salido bien: {x}', loading: 'Un momento…',
    err: { 'model unavailable': 'No he podido cargar el buscador. Comprueba tu conexión.', 'write the rule first': 'Escribe primero la regla.', 'write something first': 'Escribe algo primero.', 'another task is still running': 'Hay otra tarea en marcha. Espera a que acabe.', 'it is no longer there': 'Eso ya no está.', 'that copy is no longer kept': 'Esa copia ya no se conserva.', 'one of the two is no longer there': 'Uno de los dos ya no está.' },
    now: 'ahora mismo', min: 'hace {n} min', hour: 'hace {n} h',
  },
  en: {
    home: 'Home', memory: 'Memory', guard: 'Protection', undo: 'Recover', settings: 'Settings', skip: 'Skip to content',

    setup_title: 'Set up Midas',
    setup_text: 'Your AI agents will remember what you tell them, and do nothing dangerous without asking you. Everything stays on this computer.',
    setup_agents: 'Your agents', setup_agents_text: 'These are the ones I found here.',
    setup_none: 'I found no agents on this computer',
    setup_none_text: 'Install one, such as Claude Code, Codex, Cursor or Gemini CLI, and open Midas again.',
    setup_go: 'Turn Midas on', setup_done: 'Midas is on',
    setup_restart: 'Close your agents and open them again so they start using it.',
    codex_trust: 'Codex will ask you once to accept the protection. If it does not, type /hooks inside Codex.',

    ok_title: 'Midas is working', attention_title: 'Midas needs your attention',
    with: 'Connected to {x}.', guard_on: 'Protection is on.', guard_off: 'Protection is off.', and: 'and',
    memories_n: 'memories', memories_1: 'memory', rules_n: 'rules', rules_1: 'rule', copies_n: 'things you can recover', copies_1: 'thing you can recover',
    new_week: '{n} this week',

    p_no_agents: 'No agent uses Midas yet', p_no_agents_text: 'Connect one so it starts remembering.',
    p_not_on_path: 'Your agents cannot find Midas', p_not_on_path_text: 'The midas-mcp program is missing. Install Midas again and reopen the app.',
    p_split: 'Your agents do not share the same memory', p_split_text: 'Disconnect and connect again the ones that differ: {x}',
    p_old_model: 'Your memory could search better', p_old_model_text: 'A newer search model finds more, above all outside English. Your memories do not change.',
    p_old_model_go: 'Improve', p_update: 'There is a new version: {x}', p_update_text: 'It takes a minute and does not touch your memory.', p_update_go: 'Update',
    see_agents: 'See agents',

    guard_switch: 'Protection', guard_switch_text: 'Midas checks each command before it runs. It blocks what your rules forbid and asks when something could be lost.',
    capture_switch: 'Remember what I type', capture_switch_text: 'Keeps the important parts of your messages. Works in Claude Code, Codex and Cursor.',
    capture_none: 'Connect Claude Code, Codex or Cursor to use it.', guard_none: 'Connect Claude Code, Codex, Cursor or Gemini CLI, or install Copilot CLI, to use it.',
    agents: 'Agents', agents_text: 'Connected agents share your memory.', connect_x: 'Connect {x}', only_guard: 'Protection only', only_memory: 'Connected. Memory only: Midas cannot check its commands yet.', understood: 'Got it',
    protected: 'Protected', not_protected: 'Not protected', not_connected: 'Not connected', more_agents: 'Other supported agents', connected: 'Connected',
    last_alerts: 'Latest alerts', no_alerts: 'Midas has not had to stop anything yet.', see_all: 'See all',
    restart_x: 'Done. Close {x} and open it again for it to take effect.', restart_all: 'Done. Close your agents and open them again for it to take effect.',

    memory_text: 'What your agents know about you and your projects. You can correct it or delete it.',
    search: 'Search your memory', add: 'Add', all: 'All', all_projects: 'All projects', project: 'Project',
    k_fact: 'Fact', k_preference: 'Preference', k_constraint: 'Rule', k_chat: 'Conversation', k_commitment: 'To do', k_mission: 'Goal', k_note: 'Note',
    ks_fact: 'Facts', ks_preference: 'Preferences', ks_constraint: 'Rules', ks_chat: 'Conversations', ks_commitment: 'To do', ks_note: 'Notes', ks_mission: 'Goals',
    tab_all: 'Memories', tab_conflicts: 'Contradictions', tab_pending: 'To do',
    confirmed: 'Confirmed by you', edit: 'Correct', remove: 'Delete', past: 'History', more: 'Show more', show_all_text: 'Read it all',
    today: 'Today', yesterday: 'Yesterday', this_week: 'This week', this_month: 'This month', older: 'Earlier',
    no_memories: 'No memories yet', no_memories_text: 'They will appear here as you talk to your agents. You can also add one yourself.',
    no_results: 'Nothing matches “{x}”', no_results_text: 'Try other words.', no_filtered: 'Nothing with these filters', related: 'You may also be looking for', no_exact: 'Nothing says it in those words, but this is close',
    model_loading: 'Getting search by meaning ready…', model_missing: 'For now I only look for exact words. Searching by meaning needs a download (about 430 MB, once).', model_get: 'Download',
    model_failed: 'I could not load the search model. Check your connection.', try_again: 'Try again',
    add_title: 'Add a memory', add_hint: 'For example: I handle invoices in Madrid, mornings only', save: 'Save', cancel: 'Cancel', saved: 'Saved',
    saving_slow: 'Saving… the first time can take a while', edit_title: 'Correct', edit_text: 'The previous wording stays in the history.', removed: 'Deleted',
    remove_title: 'Delete this for good?', remove_text: 'Your agents will no longer know it. It cannot be recovered.', kind: 'What it is',
    conflicts_text: 'Two memories say different things. Choose the right one; the other stays in its history.', keep_this: 'This one is right', no_conflicts: 'Nothing contradicts itself',
    pending_text: 'Things that were left to do.', close_it: 'It is done', no_pending: 'Nothing left to do', closed: 'Marked as done',

    guard_text: 'What your agents may not do, and what they must ask you first.',
    mode: 'Protection level', m_off: 'Off', m_standard: 'Normal', m_strict: 'Strict',
    m_off_text: 'Midas does not check commands.', m_standard_text: 'Blocks what your rules forbid and asks when something could be lost. If Midas failed, your agents would carry on.',
    m_strict_text: 'Like normal, but if Midas cannot answer, the command does not run. In Gemini CLI it works like normal.',
    rules: 'Your rules', rules_text: 'Write them the way you would tell a person.', rule_hint: 'For example: never deploy to production without asking me',
    e_blocks: 'It will block it', e_asks: 'It will ask you first', e_advice: 'I cannot check this in commands. Your agents will read it, but nothing makes them obey. Try starting with “never” and naming the action.',
    e_about: 'It will block commands that mention: {x}', r_blocks: 'Blocks', r_asks: 'Asks', r_advice: 'Advice only', add_rule: 'Add rule', rule_saved: 'Rule saved',
    everywhere: 'Everywhere', where: 'Where it applies', passing: 'You said it in passing',
    no_rules: 'You have no rules yet. Try one of these:',
    s_1: 'Never force-push to main', s_2: 'Never publish anything without asking me', s_3: 'Never drop database tables', s_4: 'Never commit .env files',
    rule_remove: 'Remove this rule?', rule_remove_text: 'Midas will stop applying it from now on.', take_off: 'Remove', rule_removed: 'Rule removed',
    test: 'Try a command', test_text: 'See what Midas would do. Nothing runs.', test_hint: 'git push --force origin main', test_go: 'Try',
    t_deny: 'It would block it', t_ask: 'It would ask you first', t_pass: 'It would let it run',
    exceptions: 'Your exceptions', exceptions_text: 'Commands that always go through, or that you always want to be asked about. Your rules still win. Use * for “anything”.', exception_hint: 'docker compose down*', only_in: 'only in {x}',
    allow: 'Allow', consult: 'Ask me', allow_always: 'Always allow it', ask_always: 'Always ask me', x_passes: 'Goes through', x_asks: 'Asks', asks_saved: 'Midas will ask you first',
    no_more: 'Stop asking', no_more_done: 'Midas will not ask about that command in that folder again', settled: 'No longer asks', log: 'Log', d_deny: 'Blocked', d_ask: 'Asked',

    undo_text: 'Midas keeps a copy of what a command is about to delete. It lasts {n} days.', undo_off: 'Copies are turned off (MIDAS_GUARD_UNDO_DAYS is 0).',
    no_undo: 'Nothing to recover', no_undo_text: 'With protection on, what your agents delete will appear here.',
    restore: 'Recover', restored: 'Recovered: {x}', restored_none: 'Everything is still in its place.', restore_failed: 'Could not recover: {x}',
    files_n: '{n} files', files_1: '1 file', ref_branch: 'branch {x}', ref_stash: 'stashed changes', ref_commit: 'commits', and_more: 'and {n} more',
    restore_title: 'Recover this?', restore_text: 'It goes back to its place. If something has changed since, Midas first keeps a copy of what is there now.',

    settings_text: 'Everything you can change in Midas.', share: 'Separate memory for each project', share_text: 'Off, all your projects share one memory. On, each project has its own.',
    share_title: 'Change how memory is shared?', share_on: 'Each project will start with a memory of its own. What is already saved is not deleted, but agents will not see it inside a project.', share_off: 'All projects will use the common memory. What was saved separately is not deleted.', change: 'Change',
    searcher: 'Search model', searcher_ready: 'Downloaded and ready.', searcher_missing: 'Not downloaded. It downloads by itself the first time an agent needs it.', get_now: 'Download now', searcher_old: 'There is a better one.', searcher_words: 'Searches by words, without a model.',
    backup: 'Backup', backup_text: 'One file with all your memory, to keep or to take to another computer.', download: 'Download backup', bring: 'Import', bring_text: 'A Midas backup or an instructions file such as CLAUDE.md.', imported_n: '{n} new memories', imported_1: '1 new memory', imported_0: 'You already had all of it',
    app: 'The app', icon: 'Midas icon', icon_text: 'To open it like any other program, from your applications menu.', icon_on: 'Ready. Look for “Midas” among your applications.', icon_off: 'Icon removed',
    language: 'Language', theme: 'Appearance', th_auto: 'Automatic', th_light: 'Light', th_dark: 'Dark',
    version: 'Version {x}', check: 'Check for updates', up_to_date: 'You have the latest version', no_check: 'I could not check. Are you online?',
    advanced: 'Advanced', file: 'Your memory is in', integrity: 'Change log', integrity_ok: 'Intact: {n} changes, none tampered with', integrity_bad: 'Someone has modified the log (from change {n})',
    technical: 'Technical inspector', technical_text: 'Where each memory came from, its history and audit.', open: 'Open',
    disconnect_all: 'Remove Midas from my agents', disconnect_text: 'Disconnects them and turns protection off. Your memory is not deleted.', disconnect_title: 'Remove Midas from all your agents?', disconnect: 'Remove', disconnected: 'Midas is no longer in your agents',

    job_download: 'Downloading the search model… it can take a few minutes. You can use your agents already.', job_download_done: 'Search is ready.',
    job_reindex: 'Improving search…', job_reindex_start: 'Downloading the new search model… it can take a few minutes', job_reindex_done: 'Search improved. Close your agents and open them again.', job_update: 'Updating Midas…', job_update_done: 'Midas has been updated. Open agents keep the previous version until you close them and open them again.',
    job_failed: 'That did not work: {x}', update_failed: 'The update did not work. Close your agents and type in a terminal: midas update',
    closed_title: 'Midas has closed', closed_text: 'It closes by itself when you are not using it. Your agents keep their memory and protection. Open it again from its icon, or by typing midas in a terminal.', reload: 'Try again',
    error: 'That did not work: {x}', loading: 'One moment…', err: { 'model unavailable': 'I could not load the search model. Check your connection.' },
    now: 'just now', min: '{n} min ago', hour: '{n} h ago',
  },
};

const RISKS_ES = [  // see `risk` in midas/shellact.py
  [/^deletes a branch on the remote$/, 'borra una rama del repositorio remoto'], [/^overwrites history on the remote$/, 'reescribe el historial del repositorio remoto'],
  [/^discards uncommitted changes$/, 'descarta cambios sin guardar en git'], [/^deletes a worktree with its changes$/, 'borra un worktree con sus cambios'],
  // What reaches beyond the project (midas/reach.py).
  [/^pushes to (.+)$/, 'sube cambios a $1'], [/^publishes a tag$/, 'publica una etiqueta'], [/^publishes the image (.+)$/, 'publica la imagen $1'], [/^publishes a gist$/, 'publica un gist'],
  [/^opens an issue$/, 'abre una incidencia'], [/^opens a pull request$/, 'abre una pull request'], [/^opens a discussion$/, 'abre un debate'],
  [/^(closes|reopens|comments on|reviews|approves|changes|marks as ready|locks|transfers) (an issue|a pull request|a discussion)( and comments on it)?$/, (m, verb, thing, also) =>
    `${{ closes: 'cierra', reopens: 'reabre', 'comments on': 'comenta en', reviews: 'publica una revisión de', approves: 'aprueba', changes: 'cambia', 'marks as ready': 'marca como lista', locks: 'bloquea', transfers: 'traslada' }[verb]} ${{ 'an issue': 'una incidencia', 'a pull request': 'una pull request', 'a discussion': 'un debate' }[thing]}${also ? ' y la comenta' : ''}`],
  [/^makes the repository public$/, 'hace público el repositorio'], [/^changes the repository's (?:secrets|variables)$/, 'cambia los secretos o variables del repositorio'], [/^changes the repository \((.+)\)$/, 'cambia el repositorio ($1)'],
  [/^starts a workflow on GitHub$/, 'lanza un proceso en GitHub'], [/^changes a workflow on GitHub$/, 'cambia un proceso de GitHub'], [/^changes a published release$/, 'cambia una versión publicada'], [/^changes something on (GitHub|GitLab)$/, 'cambia algo en $1'],
  [/^sends a message through (.+)$/, 'envía un mensaje por $1'], [/^sends an email$/, 'envía un correo'], [/^sends data to (.+)$/, 'envía datos a $1'],
  [/^changes (.+), outside this project$/, 'cambia $1, que está fuera de este proyecto'], [/^changes your (.+) settings for every project$/, 'cambia tus ajustes de $1 para todos los proyectos'], [/^changes a setting of this computer$/, 'cambia un ajuste de este ordenador'],
  [/^deletes all your scheduled jobs$/, 'borra todas tus tareas programadas'], [/^replaces your scheduled jobs$/, 'sustituye tus tareas programadas'],
  [/^restarts or stops something on (.+)$/, 'reinicia o para algo en $1'], [/^changes what is installed on (.+)$/, 'cambia lo que hay instalado en $1'], [/^changes files on (.+)$/, 'cambia archivos en $1'], [/^copies files to (.+)$/, 'copia archivos a $1'],
  [/^changes the servers in the inventory$/, 'cambia los servidores del inventario'], [/^changes the cluster \((.+)\)$/, 'cambia el clúster ($1)'],
  [/^uploads to (.+)$/, 'sube archivos a $1'], [/^changes (.+) in the cloud \((.+)\)$/, 'cambia $1 en la nube ($2)'], [/^changes the app on Heroku \((.+)\)$/, 'cambia la aplicación en Heroku ($1)'],
  [/^sends the app to the store$/, 'envía la aplicación a la tienda'], [/^rebuilds the production tables$/, 'rehace las tablas de producción'], [/^erases the connected board$/, 'borra la placa conectada'], [/^writes to the connected board$/, 'graba la placa conectada'],
  // What a tool says it does (midas/tools.py).
  [/^changes something with (.+) \((.+)\)$/, 'cambia algo con $1 ($2)'], [/^runs (.+), which publishes or deploys$/, 'ejecuta $1, que publica o despliega'], [/^publishes a release$/, 'publica una versión'],
  [/^changes a published package$/, 'cambia un paquete publicado'], [/^replaces what the database has$/, 'sustituye lo que hay en la base de datos'], [/^uploads to the server$/, 'sube archivos al servidor'],
  [/^sends your commits to the server$/, 'envía tus commits al servidor'], [/^turns off or restarts this computer$/, 'apaga o reinicia este ordenador'], [/^stops or restarts (.+) on this computer$/, 'para o reinicia $1 en este ordenador'],
  [/^erases a disk$/, 'borra un disco'], [/^changes who can use (.+), outside this project$/, 'cambia quién puede usar $1, que está fuera de este proyecto'],
  [/^deletes an app or its data from the connected device$/, 'borra una aplicación o sus datos del dispositivo conectado'], [/^erases simulators and their apps$/, 'borra simuladores y sus aplicaciones'],
  [/^tells another application to (.+)$/, 'pide a otra aplicación una acción ($1)'], [/^writes (.+), outside this project$/, 'escribe $1, que está fuera de este proyecto'], [/^forgets (.+) in the (.+) state$/, 'olvida $1 en el estado de $2'], [/^deletes data kept with (.+)$/, 'borra datos guardados con $1'],
  [/^deploys it$/, 'lo despliega'], [/^deploys to production$/, 'lo despliega en producción'], [/^changes what is running \((.+)\)$/, 'cambia lo que está en marcha ($1)'], [/^replaces what is published at (.+)$/, 'sustituye lo publicado en $1'],
  [/^empties the database at (.+) before the tests \((.+)\)$/, 'vacía la base de datos de $1 antes de las pruebas ($2)'], [/^changes the hosted database$/, 'cambia la base de datos del servidor'],
  [/^undoes or empties the production database$/, 'deshace o vacía la base de datos de producción'], [/^undoes or empties the database at (.+)$/, 'deshace o vacía la base de datos de $1'],
  [/^changes the production database$/, 'cambia la base de datos de producción'], [/^changes the database at (.+)$/, 'cambia la base de datos de $1'], [/^changes (.+) in the database at (.+)$/, 'cambia $1 en la base de datos de $2'],
  [/^empties (.+) before reading it$/, 'vacía $1 antes de leerlo'], [/^empties (.+)$/, 'vacía $1'], [/^merges a pull request$/, 'fusiona una pull request'],
  [/^deletes untracked files for good$/, 'borra para siempre archivos que git no conoce'], [/^deletes a branch that may not be merged$/, 'borra una rama que quizá no está fusionada'],
  [/^deletes stashed changes$/, 'borra cambios apartados'], [/^rewrites the repository's history$/, 'reescribe el historial del repositorio'],
  [/^drops the column (.+) of (.+)$/, 'borra la columna $1 de $2'], [/^drops the table (.+)$/, 'borra la tabla $1'], [/^drops the database (.+)$/, 'borra la base de datos $1'], [/^drops (?:the )?(.+)$/, 'borra $1'],
  [/^deletes every row of (.+)$/, 'borra todas las filas de $1'], [/^changes every row of (.+)$/, 'cambia todas las filas de $1'],
  [/^deletes whatever the command before it lists$/, 'borra todo lo que liste el comando anterior'], [/^deletes files under (.+)$/, 'borra archivos dentro de $1'], [/^deletes files missing from the source$/, 'borra los archivos que no están en el origen'],
  [/^deletes whatever (.+) has that the source does not$/, 'borra lo que hay en $1 y no está en el origen'], [/^overwrites a disk$/, 'sobrescribe un disco'],
  [/^publishes a release$/, 'publica una versión'], [/^publishes the site$/, 'publica la web'], [/^destroys infrastructure$/, 'destruye infraestructura'], [/^changes live infrastructure$/, 'cambia infraestructura en uso'],
  [/^deletes container data$/, 'borra los datos de los contenedores'], [/^sends DELETE to (.+)$/, 'pide borrar $1'], [/^resets the database$/, 'vacía la base de datos'], [/^touches Midas's rules.*$/, 'toca las reglas o la protección de Midas'], [/^sends email$/, 'envía correos'],
  // What a program does through a service (`services_in` in midas/shellact.py).
  [/^sends a message (?:on|with) (.+)$/, 'envía un mensaje por $1'], [/^posts on (.+)$/, 'publica en $1'], [/^calls (.+) in the cloud$/, 'llama a $1 en la nube'],
  [/^moves money or changes subscriptions in Stripe$/, 'mueve dinero o cambia suscripciones en Stripe'], [/^overwrites (\d+ files? git cannot give back: .+)$/, 'sobrescribe $1'],
  [/^deletes rows in the database at (.+)$/, 'borra filas de la base de datos de $1'], [/^deletes the local cluster (.*)$/, 'borra el clúster local $1'],
 [/^deletes data from a script$/, 'borra datos desde un script'], [/^deletes (.+) from a script$/, 'borra $1 desde un script'], [/^deletes cloud resources$/, 'borra recursos en la nube'], [/^deletes (?:the )?(.+)$/, 'borra $1'],
];
const risk = s => { const hit = RISKS_ES.find(([re]) => re.test(s)); return hit ? found(s.replace(...hit)) : `puede ser peligroso (${s})`; };
const found = s => s.replace(/(\d+) files? git cannot give back: /, (m, n) => `${n === '1' ? '1 archivo' : n + ' archivos'} que git no puede devolver: `).replace(' and ', ' y ');
const named = s => s.replace('run by', 'desde').replace(/"(.*?)"/g, '«$1»');
// The guard speaks to the agents, in English; here it is read by a person.
const REASONS_EN = [
  [/^a saved rule forbids (.+?): "(.*?)" \(memory \w+\).*$/, 'Your rule “$2” forbids $1.'],
  [/^(.+?): you once said "(.*?)" \(memory \w+\)$/, '$1: you once said “$2”.'],
  [/^(?:this|"(.+?)") is something you want to be asked about,.*$/, 'You wanted to be asked about this command.'],
  [/^(?:this|"(.+?)") (.+?), and you have not approved it in this session$/, (m, script, what) => `${script ? `“${script}”` : 'This command'} ${what}, and you had not asked for it.`],
];
const REASONS_ES = [
  [/^a saved rule forbids (.+?): "(.*?)" \(memory \w+\).*$/, (m, what, rule) => `Tu regla «${rule}» prohíbe ${what === 'this' ? 'esto' : named(what)}.`],
  [/^(.+?) may break your rule "(.*?)"$/, (m, what, rule) => `${named(what)} puede ir contra tu regla «${rule}».`],
  [/^(.+?): you once said "(.*?)" \(memory \w+\)$/, (m, what, said) => `${named(what)}: una vez dijiste «${said}».`],
  [/^(.+?): you said "(.*?)"$/, (m, what, said) => `${named(what)}: dijiste «${said}».`],
  [/^(?:this|"(.+?)") is something you want to be asked about,.*$/, 'Pediste que te preguntara por este comando.'],
  [/^(?:this|"(.+?)") (.+?), and you have not approved it in this session$/, (m, script, what) => `${script ? `«${script}»` : 'Este comando'} ${risk(what)}, y no lo habías pedido.`],
];

const store = { get: k => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private window */ } } };
let lang = store.get('midas-lang') || ((navigator.language || 'en').toLowerCase().startsWith('es') ? 'es' : 'en');
const fill = (s, v) => s.replace(/\{(\w+)\}/g, (m, k) => (k in v ? v[k] : m));
const t = (key, v = {}) => fill(TEXT[lang][key] ?? key, v);
const plural = (key, n, v = {}) => t(`${key}_${n === 0 && TEXT[lang][`${key}_0`] ? 0 : n === 1 ? 1 : 'n'}`, { n: num(n), ...v });
const num = n => new Intl.NumberFormat(lang).format(n);
const problem = e => TEXT[lang].err[e] || t('error', { x: e });
const reason = s => s.replace(/\. Midas has a copy.*$/, '').replace(/\.$/, '').split(/; (?=["t])/).map(part => {
  for (const [re, say] of lang === 'es' ? REASONS_ES : REASONS_EN) if (re.test(part)) return part.replace(re, say);
  return part;
}).join(' ');
