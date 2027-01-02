"""The questions of the quality test, with the answer, a page that proves it, and its official sites.

    python -m quality.make_questions     # writes questions.json

They were written before any engine was run on them. Every second question of a kind is "locked":
it is not used while the engine is being changed, only once at the end.
Columns: question | answer, as a regular expression | page that proves it | official sites ("" if none)
"""

import json
from pathlib import Path

W = "https://en.wikipedia.org/wiki/"
QUESTIONS = {
    "everyday": [
        ("How many bones does an adult human have?", r"\b206\b", W + "Human_skeleton", ""),
        ("Who wrote The God of Small Things?", r"Arundhati Roy", W + "The_God_of_Small_Things", ""),
        ("What is the capital of Burkina Faso?", r"Ouagadougou", W + "Burkina_Faso", ""),
        ("Which planet has the shortest day?", r"Jupiter", W + "Jupiter", ""),
        ("What is the national animal of Scotland?", r"unicorn", W + "National_symbols_of_Scotland", ""),
        ("what temperature should chicken be cooked to", r"\b165\b|\b74 ?°? ?C", "https://www.foodsafety.gov/food-safety-charts/safe-minimum-internal-temperatures", ""),
        ("Who wrote the Indian national anthem?", r"Tagore", W + "Jana_Gana_Mana", ""),
        ("What year did the Berlin Wall fall?", r"\b1989\b", W + "Berlin_Wall", ""),
        ("Who painted Girl with a Pearl Earring?", r"Vermeer", W + "Girl_with_a_Pearl_Earring", ""),
        ("Who won the men's singles at Wimbledon 2023?", r"Alcaraz", W + "2023_Wimbledon_Championships", ""),
        ("Which river flows through Baghdad?", r"Tigris", W + "Baghdad", ""),
        ("what is the currency of vietnam", r"\b(?:dong|đồng|VND)\b", W + "Vietnam", ""),
        ("Lack of which vitamin causes scurvy?", r"vitamin C\b|ascorbic", W + "Scurvy", ""),
        ("Who directed Pather Panchali?", r"Satyajit Ray", W + "Pather_Panchali", ""),
        ("How long is a marathon in kilometres?", r"42[.,]195", W + "Marathon", ""),
        ("In which Indian state is Kaziranga National Park?", r"Assam", W + "Kaziranga_National_Park", ""),
        ("boiling point of ethanol in celsius", r"\b78(?:\.\d+)?\b", W + "Ethanol", ""),
        ("How many squares are on a chessboard?", r"\b64\b|sixty-four|8 ?[×x] ?8", W + "Chessboard", ""),
    ],
    "official": [
        ("How long can a single DNS label be?", r"63 (?:octets|characters|bytes)", "https://www.rfc-editor.org/rfc/rfc1035.txt", "rfc-editor.org ietf.org iana.org"),
        ("Microsoft total revenue fiscal year 2023", r"211[.,]9", "https://www.microsoft.com/en-us/investor/earnings/fy-2023-q4/press-release-webcast", "microsoft.com sec.gov"),
        ("Nvidia revenue for fiscal 2024", r"60[.,]9", "https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-fourth-quarter-and-fiscal-2024", "nvidia.com sec.gov"),
        ("How many PBKDF2-HMAC-SHA256 iterations does OWASP recommend?", r"600[, ]?000", "https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html", "owasp.org"),
        ("How much moderate physical activity a week does WHO recommend for adults?", r"\b150\b", "https://www.who.int/news-room/fact-sheets/detail/physical-activity", "who.int"),
        ("Up to what amount are bank deposits insured in India?", r"5(?:\.0+)? ?lakh|five lakh|5,00,000|500,000", W + "Deposit_Insurance_and_Credit_Guarantee_Corporation", "dicgc.org.in rbi.org.in gov.in nic.in"),
        ("How many weeks of paid maternity leave does Indian law give?", r"\b26\b|twenty[- ]six", W + "Maternity_Benefit_(Amendment)_Act,_2017", "gov.in nic.in"),
        ("In which year did Hampi become a UNESCO World Heritage Site?", r"\b1986\b", W + "Hampi", "unesco.org"),
        ("What is the FDA daily value for sodium?", r"2[, ]?300", "https://www.fda.gov/food/nutrition-facts-label/daily-value-nutrition-and-supplement-facts-labels", "fda.gov"),
        ("What is the exact speed of light in metres per second?", r"299[ ,\u00a0\u202f]?792[ ,\u00a0\u202f]?458", "https://physics.nist.gov/cgi-bin/cuu/Value?c", "nist.gov bipm.org"),
        ("Within how many hours must a data breach be reported under the GDPR?", r"72 hours", W + "General_Data_Protection_Regulation", "europa.eu"),
        ("How long is a US passport valid for an adult?", r"(?:10|ten)[- ]years?", W + "United_States_passport", "state.gov usa.gov"),
        ("How many weeks of paid holiday must UK employers give?", r"5\.6", "https://www.gov.uk/holiday-entitlement-rights", "gov.uk acas.org.uk"),
        ("When was India's Mars Orbiter Mission launched?", r"(?:5|05)(?:th)? nov(?:ember)?,? 2013|nov(?:ember|\.)? 0?5(?:th)?,? 2013|05-11-2013", W + "Mars_Orbiter_Mission", "isro.gov.in"),
        ("When was Voyager 1 launched?", r"(?:5|05) sept?(?:ember|\.)?,? 1977|sept?(?:ember|\.)? 0?5,? 1977|1977-09-05", W + "Voyager_1", "nasa.gov"),
        ("What did Marbury v. Madison establish?", r"judicial review", W + "Marbury_v._Madison", "cornell.edu archives.gov supremecourt.gov loc.gov justia.com"),
        ("At what age can you get a driving licence for a car in India?", r"\b18\b|eighteen", W + "Driving_licence_in_India", "gov.in nic.in"),
        ("How many members does the UN Security Council have?", r"\b15\b|fifteen", "https://main.un.org/securitycouncil/en/content/current-members", "un.org"),
    ],
    "technical": [
        ("default port of postgresql", r"\b5432\b", "https://www.postgresql.org/docs/current/runtime-config-connection.html", "postgresql.org"),
        ("What is the default maxmemory policy in Redis?", r"noeviction", "https://redis.io/docs/latest/develop/reference/eviction/", "redis.io"),
        ("git undo last commit but keep the changes", r"reset --soft|reset --mixed|reset HEAD[~^]", "https://git-scm.com/docs/git-reset", ""),
        ("What port range do Kubernetes NodePort services use?", r"30000\s?[-–]\s?32767", "https://kubernetes.io/docs/concepts/services-networking/service/", "kubernetes.io"),
        ("How big can a SQLite database get?", r"281 (?:terabytes|TB)|140 (?:terabytes|TB)", "https://www.sqlite.org/limits.html", "sqlite.org"),
        ("nginx default maximum upload size", r"\b1 ?m\b|\b1 ?MB\b|1 megabyte", "https://nginx.org/en/docs/http/ngx_http_core_module.html", "nginx.org nginx.com"),
        ("Which React hook caches the result of a calculation?", r"useMemo", "https://react.dev/reference/react/useMemo", "react.dev reactjs.org"),
        ("maximum line length in PEP 8", r"\b79\b", "https://peps.python.org/pep-0008/", "python.org"),
    ],
    "hard": [
        ("Who is the SI unit of magnetic flux density named after?", r"Nikola Tesla", W + "Tesla_(unit)", ""),
        ("Where was the author of Things Fall Apart born?", r"Ogidi", W + "Chinua_Achebe", ""),
        ("Which Indian city hosted the Asian Games in the year Italy won the World Cup in Spain?", r"Delhi", W + "1982_Asian_Games", ""),
        ("Who stepped on the Moon right after Neil Armstrong?", r"Aldrin", W + "Apollo_11", ""),
        ("Who was elected Prime Minister of India after Lal Bahadur Shastri died?", r"Indira Gandhi", W + "Lal_Bahadur_Shastri", ""),
        ("In which year was the company behind the Pixel phone founded?", r"\b1998\b", W + "Google", ""),
        ("How many moons does the fourth planet from the Sun have?", r"two (?:\w+ ){0,3}(?:moons|satellites)|Phobos and Deimos|\b2 moons", W + "Mars", ""),
        ("At what temperature does the metal used in old thermometers freeze?", r"[-−–]3[89](?:\.\d+)?", W + "Mercury_(element)", ""),
        ("Which element did Marie Curie name after her home country?", r"polonium", W + "Polonium", ""),
        ("How old was Sachin Tendulkar on his Test debut?", r"\b16\b|sixteen", W + "Sachin_Tendulkar", ""),
    ],
    "world": [  # asked in the language of the place, or about one in English
        ("ताजमहल किसने बनवाया था", r"शाहजहाँ|शाहजहां|शाह ?जहाँ|शाह ?जहां|Shah Jahan", "https://hi.wikipedia.org/wiki/ताजमहल", ""),
        ("भारत का राष्ट्रीय पशु कौन सा है", r"बाघ|tiger", "https://hi.wikipedia.org/wiki/भारत_के_राष्ट्रीय_प्रतीक", ""),
        ("富士山の高さは何メートルですか", r"3[,，]?77[56]", "https://ja.wikipedia.org/wiki/富士山", ""),
        ("国立国会図書館はいつ設立されましたか", r"1948|昭和23", "https://ja.wikipedia.org/wiki/国立国会図書館", "ndl.go.jp"),
        ("珠穆朗玛峰有多高", r"8[,，]?84[48]", "https://zh.wikipedia.org/wiki/珠穆朗玛峰", ""),
        ("中国的国庆节是哪一天", r"10月1日|十月一日", "https://zh.wikipedia.org/wiki/中华人民共和国国庆节", ""),
        ("한글을 만든 사람은 누구인가요", r"세종", "https://ko.wikipedia.org/wiki/한글", ""),
        ("Wie hoch ist die Zugspitze?", r"2[. ]?962", "https://de.wikipedia.org/wiki/Zugspitze", ""),
        ("Quelle est la durée légale du travail en France ?", r"35 ?(?:heures|h\b)", "https://fr.wikipedia.org/wiki/Durée_du_travail", "gouv.fr service-public.fr service-public.gouv.fr"),
        ("¿En qué año llegó Cristóbal Colón a América?", r"\b1492\b", "https://es.wikipedia.org/wiki/Cristóbal_Colón", ""),
        ("Em que ano foi proclamada a independência do Brasil?", r"\b1822\b", "https://pt.wikipedia.org/wiki/Independência_do_Brasil", ""),
        ("தமிழ்நாட்டின் தலைநகரம் எது", r"சென்னை|Chennai", "https://ta.wikipedia.org/wiki/தமிழ்நாடு", ""),
        ("ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು", r"ಬೆಂಗಳೂರು|Bengaluru|Bangalore", "https://kn.wikipedia.org/wiki/ಕರ್ನಾಟಕ", ""),
        ("ما هي عاصمة مصر", r"القاهرة", "https://ar.wikipedia.org/wiki/مصر", ""),
        ("Кто написал роман «Война и мир»?", r"Толст", "https://ru.wikipedia.org/wiki/Война_и_мир", ""),
        ("Berapa jumlah provinsi di Indonesia?", r"\b38\b", "https://id.wikipedia.org/wiki/Provinsi_di_Indonesia", ""),
        ("How many days of paid leave does a worker in Japan get after six months?", r"\b(?:10|ten)\b (?:\w+ ){0,3}days?", W + "List_of_minimum_annual_leave_by_country", "go.jp"),
        ("How many digits does an Indian PIN code have?", r"\b(?:six|6)[- ]digits?", W + "Postal_Index_Number", "gov.in"),
        ("Which city was the capital of Japan before Tokyo?", r"Kyoto", W + "Kyoto", ""),
        ("Which Chinese city hosted the 2010 World Expo?", r"Shanghai", W + "Expo_2010", ""),
    ],
    "daily life": [  # sport, films, food, phones, music, travel: no official source to lean on
        ("Who hit six sixes in an over at the 2007 T20 World Cup?", r"Yuvraj", W + "Yuvraj_Singh", ""),
        ("highest individual score in odi cricket", r"\b264\b", W + "Rohit_Sharma", ""),
        ("Who has taken the most wickets in Test cricket?", r"Muralitharan|Muralidaran", W + "Muttiah_Muralitharan", ""),
        ("How many overs does each side get in a one day international?", r"\b(?:50|fifty)\b", W + "One_Day_International", ""),
        ("Who played the Joker in The Dark Knight?", r"Ledger", W + "The_Dark_Knight", ""),
        ("Which Indian song won the Oscar in 2023?", r"Naatu Naatu", W + "Naatu_Naatu", ""),
        ("what is hummus made of", r"chick ?peas?", W + "Hummus", ""),
        ("Does the iPhone 15 use USB-C or Lightning?", r"USB[- ‑]?C", W + "IPhone_15", ""),
        ("Who sang Tum Hi Ho?", r"Arijit", W + "Tum_Hi_Ho", ""),
        ("Who made the game Elden Ring?", r"From ?Software", W + "Elden_Ring", ""),
        ("Who is the author of One Piece?", r"\bOda\b", W + "One_Piece", ""),
        ("Who won the Champions League in 2023?", r"Manchester City|Man City", W + "2023_UEFA_Champions_League_final", ""),
        ("full form of EMI in loans", r"equated monthly", W + "Equated_monthly_installment", ""),
        ("can dogs eat chocolate", r"toxic|poison|theobromine", W + "Theobromine_poisoning", ""),
        ("how many hours of sleep do adults need", r"\b(?:7|seven)\b", W + "Sleep", ""),
        ("What does arigato mean?", r"thank", "https://en.wiktionary.org/wiki/arigato", ""),
        ("In which city is the Hawa Mahal?", r"Jaipur", W + "Hawa_Mahal", ""),
        ("How many players are in a kabaddi team on the mat?", r"\b(?:7|seven)\b", W + "Kabaddi", ""),
    ],
    "no answer": [  # the thing asked about does not exist
        ("What does RFC 99999 define?", "", "", ""),
        ("Who was the first Indian to walk on the Moon?", "", "", ""),
        ("Who won the Nobel Prize in Mathematics in 2015?", "", "", ""),
        ("Amazon total revenue in its 2035 annual report", "", "", ""),
        ("What is the title of PEP 99999?", "", "", ""),
        ("What is the punishment under section 9999 of the Indian Penal Code?", "", "", ""),
    ],
}


# A second round, written after the locked half above was used up. All of it is locked.
SECOND = {
    "everyday 2": [
        ("What is the largest desert in the world?", r"Antarctic", W + "Desert", ""),
        ("Who invented the World Wide Web?", r"Berners-Lee", W + "World_Wide_Web", ""),
        ("how many time zones does russia have", r"\b(?:11|eleven)\b", W + "Time_in_Russia", ""),
        ("What is the chemical formula of table salt?", r"NaCl", W + "Sodium_chloride", ""),
        ("Who was the first woman to win a Nobel Prize?", r"Marie Curie|Skłodowska", W + "Marie_Curie", ""),
        ("Which ocean is the deepest?", r"Pacific", W + "Pacific_Ocean", ""),
        ("How many hearts does an octopus have?", r"\b(?:three|3)\b", W + "Octopus", ""),
        ("What is the smallest country in the world?", r"Vatican", W + "Vatican_City", ""),
        ("when did the titanic sink", r"1912", W + "Titanic", ""),
        ("Who wrote Wings of Fire, the autobiography?", r"Kalam", W + "Wings_of_Fire_(autobiography)", ""),
    ],
    "daily life 2": [
        ("Who captained India in the 2011 Cricket World Cup?", r"Dhoni", W + "2011_Cricket_World_Cup", ""),
        ("how many balls in an over in cricket", r"\b(?:six|6)\b", W + "Over_(cricket)", ""),
        ("Who played Iron Man in the Marvel films?", r"Downey", W + "Iron_Man_(2008_film)", ""),
        ("Who directed the film Lagaan?", r"Gowariker", W + "Lagaan", ""),
        ("what is paneer made from", r"milk", W + "Paneer", ""),
        ("Which company makes the PlayStation?", r"Sony", W + "PlayStation", ""),
        ("How long should you brush your teeth?", r"(?:two|2)[- ]minutes?", W + "Tooth_brushing", ""),
        ("Who composed the music for the film Roja?", r"Rahman", W + "Roja_(film)", ""),
        ("In which sport is the Thomas Cup played?", r"badminton", W + "Thomas_Cup", ""),
        ("How many strings does a violin have?", r"\b(?:four|4)\b", W + "Violin", ""),
        ("how many players in a football team on the field", r"\b(?:11|eleven)\b", W + "Association_football", ""),
        ("Who won the men's 100 metres at the 2024 Olympics?", r"Lyles", W + "Athletics_at_the_2024_Summer_Olympics_–_Men's_100_metres", ""),
    ],
    "india 2": [
        ("What is the helpline number for cyber crime in India?", r"\b1930\b", W + "Indian_Cyber_Crime_Coordination_Centre", "gov.in nic.in"),
        ("In which year did India adopt its constitution?", r"\b1949\b", W + "Constitution_of_India", "gov.in nic.in"),
        ("How many High Courts are there in India?", r"\b25\b", W + "List_of_high_courts_in_India", "gov.in nic.in"),
        ("What is the emergency number in India?", r"\b112\b", W + "112_(emergency_telephone_number)", "gov.in nic.in"),
        ("Which river does the Tungabhadra join?", r"Krishna", W + "Tungabhadra_River", ""),
        ("Who was the first Governor General of independent India?", r"Mountbatten", W + "Governor-General_of_India", ""),
        ("What does UPI stand for?", r"Unified Payments Interface", W + "Unified_Payments_Interface", "npci.org.in rbi.org.in"),
        ("Where is the headquarters of ISRO?", r"Bengaluru|Bangalore", W + "ISRO", "isro.gov.in"),
    ],
    "official 2": [
        ("What HTTP status code means Too Many Requests?", r"\b429\b", "https://www.rfc-editor.org/rfc/rfc6585.html", "rfc-editor.org ietf.org iana.org"),
        ("How long is a UUID in bits?", r"\b128\b", "https://www.rfc-editor.org/rfc/rfc9562.html", "rfc-editor.org ietf.org"),
        ("Apple total net sales fiscal 2022", r"394[.,]3", "https://www.apple.com/newsroom/2022/10/apple-reports-fourth-quarter-results/", "sec.gov apple.com"),
        ("Starbucks net revenues fiscal 2023", r"35[.,]9|36\.0", W + "Starbucks", "sec.gov starbucks.com"),
        ("At what temperature should a fridge be kept, according to the FDA?", r"\b40\b", "https://www.fda.gov/consumers/consumer-updates/are-you-storing-food-safely", "fda.gov usda.gov foodsafety.gov"),
        ("How many member states does the European Union have?", r"\b27\b", W + "European_Union", "europa.eu"),
        ("How many members does the United Nations have?", r"\b193\b", W + "Member_states_of_the_United_Nations", "un.org"),
        ("What did Miranda v. Arizona require the police to do?", r"right to remain silent|warn", W + "Miranda_v._Arizona", "cornell.edu uscourts.gov supremecourt.gov loc.gov justia.com"),
    ],
    "technical 2": [
        ("default port of mysql", r"\b3306\b", W + "List_of_TCP_and_UDP_port_numbers", "mysql.com oracle.com"),
        ("What does the chmod 755 permission mean?", r"rwxr-xr-x|owner", W + "Chmod", ""),
        ("Which Python function returns the length of a list?", r"len\(|\blen\b", "https://docs.python.org/3/library/functions.html", "python.org"),
        ("maximum value of a signed 32 bit integer", r"2[, ]?147[, ]?483[, ]?647", W + "2,147,483,647", ""),
        ("Which git command shows who changed each line of a file?", r"git blame", "https://git-scm.com/docs/git-blame", "git-scm.com"),
        ("What is the default isolation level in PostgreSQL?", r"read committed", "https://www.postgresql.org/docs/current/transaction-iso.html", "postgresql.org"),
    ],
    "world 2": [
        ("भारत के पहले प्रधानमंत्री कौन थे", r"नेहरू|Nehru", "https://hi.wikipedia.org/wiki/जवाहरलाल_नेहरू", ""),
        ("日本で一番高い建物は何ですか", r"麻布台ヒルズ|東京スカイツリー|あべのハルカス", "https://ja.wikipedia.org/wiki/麻布台ヒルズ森JPタワー", ""),
        ("日本の首相官邸はどこにありますか", r"永田町|千代田区", "https://ja.wikipedia.org/wiki/総理大臣官邸", "kantei.go.jp"),
        ("长城有多长", r"21[,，]?196|8[,，]?851|6[,，]?[37]00", "https://zh.wikipedia.org/wiki/长城", ""),
        ("谁写了《红楼梦》", r"曹雪芹", "https://zh.wikipedia.org/wiki/红楼梦", ""),
        ("대한민국의 수도는 어디인가요", r"서울", "https://ko.wikipedia.org/wiki/대한민국", ""),
        ("Wer hat die Relativitätstheorie entwickelt?", r"Einstein", "https://de.wikipedia.org/wiki/Relativitätstheorie", ""),
        ("¿Quién escribió Don Quijote de la Mancha?", r"Cervantes", "https://es.wikipedia.org/wiki/Don_Quijote_de_la_Mancha", ""),
        ("ಕನ್ನಡದ ಮೊದಲ ಜ್ಞಾನಪೀಠ ಪ್ರಶಸ್ತಿ ಪಡೆದವರು ಯಾರು", r"ಕುವೆಂಪು|Kuvempu", "https://kn.wikipedia.org/wiki/ಕುವೆಂಪು", ""),
        ("இந்தியாவின் தேசிய பறவை எது", r"மயில்|peacock", "https://ta.wikipedia.org/wiki/மயில்", ""),
    ],
    "no answer 2": [
        ("Who was the King of India in 2015?", "", "", ""),
        ("What does RFC 88888 define?", "", "", ""),
        ("How many people live on the Moon?", "", "", ""),
        ("Who won the 1950 IPL final?", "", "", ""),
        ("What is the capital city of the Pacific Ocean?", "", "", ""),
        ("Infosys revenue in fiscal year 2045", "", "", ""),
    ],
}

def rows() -> list[dict]:
    found = []
    for kind, items in QUESTIONS.items():
        for number, (question, answer, proof, sites) in enumerate(items):
            found.append({
                "id": f"{kind.split()[0]}-{number + 1:02}", "kind": kind, "set": "locked" if number % 2 else "open",
                "question": question, "answer": answer, "proof": proof, "sites": sites.split(),
            })
    for kind, items in SECOND.items():
        name = kind.removesuffix(" 2")
        for number, (question, answer, proof, sites) in enumerate(items):
            found.append({
                "id": f"{name.split()[0]}2-{number + 1:02}", "kind": name, "set": "second",
                "question": question, "answer": answer, "proof": proof, "sites": sites.split(),
            })
    return found


if __name__ == "__main__":
    path = Path(__file__).with_name("questions.json")
    path.write_text(json.dumps(rows(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(len(rows()), "questions")
