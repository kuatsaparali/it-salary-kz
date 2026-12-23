"""Structured features read from a vacancy: used both for training and for new vacancies in the demo."""
import re

IT_ROLES = ["Программист, разработчик", "Специалист технической поддержки", "Системный администратор",
            "Специалист по информационной безопасности", "Бизнес-аналитик", "Тестировщик", "Системный инженер",
            "Сетевой инженер", "Системный аналитик", "BI-аналитик, аналитик данных", "DevOps-инженер", "Дата-сайентист",
            "Директор по информационным технологиям (CIO)", "Руководитель отдела аналитики", "Продуктовый аналитик",
            "Руководитель группы разработки", "Менеджер продукта", "Технический директор (CTO)", "Технический писатель"]

LEVELS = [("head", r"руководител|директор|начальник|\bcto\b|\bcio\b|\bhead\b"),
          ("lead", r"\blead\b|тимлид|тим[- ]?лид|team ?lead|\bлид\b"),
          ("senior", r"senior|сеньор|синьор|старш|ведущ|главн"),
          ("middle", r"middle|мидл"),
          ("junior", r"junior|джуниор|джун\b|младш"),
          ("intern", r"стаж[её]р|стажировк|\bintern|trainee")]

SKILLS = {
    "python": r"python", "java": r"java(?!\s*script)", "javascript": r"javascript|js", "typescript": r"typescript",
    "php": r"php", "csharp": r"c#|с#", "cpp": r"[cс]\+\+|[cс]/[cс]\+\+", "go": r"golang|go(?=[ -]разработчик|[ -]developer)",
    "kotlin": r"kotlin", "swift": r"swift", "ruby": r"ruby", "scala": r"scala", "1c": r"[1][cс](?:[: -]?\w+)?",
    "html_css": r"html5?|css3?|sass|scss", "react": r"react(?:\.?js)?", "react_native": r"react native", "vue": r"vue(?:\.?js)?(?:\s?\d)?",
    "angular": r"angular(?:js)?", "node": r"node(?:\.?js)?", "jquery": r"jquery", "flutter": r"flutter", "android": r"android", "ios": r"ios",
    "spring": r"spring(?: boot| framework)?", "django": r"django", "fastapi": r"fastapi", "flask": r"flask", "laravel": r"laravel",
    "dotnet": r"\.?net core|asp\.net|\.net", "bitrix": r"битрикс\w*|bitrix\w*", "wordpress": r"wordpress",
    "sql": r"sql", "postgresql": r"postgres(?:ql)?", "mysql": r"mysql", "mssql": r"ms ?sql(?: server)?", "oracle": r"oracle",
    "mongodb": r"mongo(?:db)?", "redis": r"redis", "clickhouse": r"clickhouse", "elasticsearch": r"elastic(?:search)?|elk",
    "kafka": r"kafka", "rabbitmq": r"rabbit(?:mq)?", "docker": r"docker", "kubernetes": r"kubernetes|k8s", "ci_cd": r"ci/cd|jenkins|gitlab ci",
    "git": r"git|gitlab|github", "linux": r"linux|ubuntu|debian|centos", "windows_server": r"windows server", "active_directory": r"active directory|ad",
    "terraform_ansible": r"terraform|ansible", "cloud": r"aws|azure|gcp|google cloud", "nginx": r"nginx", "monitoring": r"zabbix|grafana|prometheus",
    "vmware": r"vmware|hyper-v|proxmox", "networks": r"tcp/ip|vpn|dns|dhcp|vlan|lan|ospf|bgp", "cisco": r"cisco|mikrotik",
    "security": r"siem|dlp|pentest|пентест|soc|iso 27001", "rest_api": r"rest(?:ful)?(?: api)?", "soap": r"soap", "microservices": r"микросервис\w*|microservices?",
    "bpmn_uml": r"bpmn|uml", "jira": r"jira|confluence", "scrum": r"scrum|agile|kanban", "postman": r"postman", "selenium": r"selenium|playwright|cypress",
    "power_bi": r"power ?bi|tableau|superset", "excel": r"excel", "airflow_spark": r"airflow|spark|hadoop", "ml": r"machine learning|машинн\w+ обучени\w*|pytorch|tensorflow|scikit-learn",
    "helpdesk": r"help ?desk|service ?desk", "pc_repair": r"(?:ремонт|сборка|диагностика|настройка) пк|оргтехник\w*|картридж\w*|принтер\w*", "video_surveillance": r"видеонаблюден\w*|скуд",
    "figma": r"figma", "sap": r"sap", "erp_crm": r"erp|crm",
}
SKILLS = {k: re.compile(rf"(?<![\w#+]){'(?:' + p + ')'}(?![\w#+])", re.I) for k, p in SKILLS.items()}
CEFR = [("C", r"\bc1\b|\bc2\b|\bс1\b|\bс2\b|advanced|fluent|свободн(?!\w* чтени)"), ("B2", r"\bb2\b|\bв2\b|upper"),
        ("B1", r"\bb1\b|\bв1\b|intermediate|средн|разговорн"), ("A", r"\ba1\b|\ba2\b|\bа1\b|\bа2\b|elementary|basic|базов|техническ|чтени")]


def level(title, text):
    # The title states the level most reliably; "junior/middle" style titles take the higher one.
    for name, p in LEVELS:
        if re.search(p, title, re.I):
            return name
    found = [n for n, p in LEVELS[2:5] if re.search(p.split("|")[0], text, re.I)]
    return found[0] if len(found) == 1 else "unknown"


def english(text):
    # Look right after the word "English" (levels before it often belong to another language).
    after = [text[m.end():m.end() + 60].lower() for m in re.finditer(r"англ\w*(?: язык\w*)?|english", text, re.I)]
    if not after:
        return "none"
    if re.search(r"свободн\w* (?:владени\w* )?англ|fluent english|advanced english", text, re.I):
        return "C"
    return next((n for n, p in CEFR if any(re.search(p, w) for w in after)), "mentioned")


def work_format(schedule, text):
    if re.search(r"гибрид\w* (?:график|формат|режим)|гибрид\b|hybrid", text, re.I):
        return "hybrid"
    return "remote" if schedule == "remote" else "onsite"
