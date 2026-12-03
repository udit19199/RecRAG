Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=e91351024399dba2 ===
Gold sentences and facts:
Sentence 0: Considered to be one of the biggest and most ambitious film projects ever undertaken, with an overall budget of $281 million (some sources say $310 - $330 million), the entire project took eight years, with the filming for all three films done simultaneously and entirely in New Zealand, Jackson's native country. Each film in the series also had special extended editions released on DVD a year after their respective theatrical releases. While the films follow the book's general storyline, they do omit some of the novel's plot elements and include some additions to and deviations from the source material.
  Fact 0.0: The film project is considered one of the biggest and most ambitious film projects ever undertaken.
  Fact 0.1: The film project had an overall budget of $281 million.
  Fact 0.2: Some sources say the budget was $310–$330 million.
  Fact 0.3: The entire project took eight years.
  Fact 0.4: The filming for all three films was done simultaneously.
  Fact 0.5: The films were filmed entirely in New Zealand, Jackson's native country.
  Fact 0.6: Each film in the series had special extended editions released on DVD a year after its theatrical release.
  Fact 0.7: The films follow the book's general storyline.
  Fact 0.8: The films omit some of the novel's plot elements.
  Fact 0.9: The films include some additions to and deviations from the source material.
Sentence 1: On 6 February 1840, Hobson and about forty Māori chiefs signed the Treaty of Waitangi at Waitangi in the Bay of Islands. Copies of the Treaty were subsequently taken around the country to be signed by other chiefs. A significant number refused to sign or were not asked but, in total, more than five hundred Māori eventually signed.
  Fact 1.0: On 6 February 1840, Hobson and about forty Māori chiefs signed the Treaty of Waitangi at Waitangi in the Bay of Islands.
  Fact 1.1: Copies of the Treaty were subsequently taken around the country to be signed by other chiefs.
  Fact 1.2: A significant number of chiefs refused to sign or were not asked.
  Fact 1.3: In total, more than five hundred Māori eventually signed the Treaty.

Retrieved items:
<item 1>
Graph query row:
country: New Zealand
founding_date: 1858
film_series: The Lord of the Rings trilogy
connections: ['RELATED_TO', 'RELATED_TO', 'RELATED_TO', 'RELATED_TO']
</item 1>

<item 2>
The Lord of the Rings (film series)
Tolkien Starring Elijah Wood Ian McKellen Liv Tyler Viggo Mortensen Sean Astin Cate Blanchett John Rhys - Davies Bernard Hill Billy Boyd Dominic Monaghan
Orlando Bloom Christopher Lee Hugo Weaving Miranda Otto David Wenham Brad Dourif Karl Urban John Noble Sean Bean Ian Holm Andy Serkis (See below) Music by
Howard Shore Cinematography Andrew Lesnie Edited by John Gilbert (The Fellowship of the Ring) Michael J. Horton Jabez Olssen (The Two Towers) Jamie Selkirk (The
Return of the King) Production company WingNut Films The Saul Zaentz Company Distributed by New Line Cinema Release date 19 December 2001 (2001 - 12 - 19) (The
Fellowship of the Ring) 18 December 2002 (2002 - 12 - 18) (The Two Towers) 17 December 2003 (2003 - 12 - 17) (The Return of the King) Running time 558 minutes
(theatrical edition length) Country New Zealand United States Language English Budget $281,000,000 Box office $2,917,506,956
</item 2>

<item 3>
The Lord of the Rings (film series)
Considered to be one of the biggest and most ambitious film projects ever undertaken, with an overall budget of $281 million (some sources say $310 - $330
million), the entire project took eight years, with the filming for all three films done simultaneously and entirely in New Zealand, Jackson's native country.
Each film in the series also had special extended editions released on DVD a year after their respective theatrical releases. While the films follow the book's
general storyline, they do omit some of the novel's plot elements and include some additions to and deviations from the source material.
</item 3>

<item 4>
The Lord of the Rings (film series)
The Lord of the Rings is a film series consisting of three high fantasy adventure films directed by Peter Jackson. They are based on the novel The Lord of the
Rings by J.R.R. Tolkien. The films are subtitled The Fellowship of the Ring (2001), The Two Towers (2002) and The Return of the King (2003). They are a New
Zealand - American venture produced by WingNut Films and The Saul Zaentz Company and distributed by New Line Cinema.
</item 4>

<item 5>
The Lord of the Rings
The Lord of the Rings is an epic high fantasy novel written by English author and scholar J.R.R. Tolkien. The story began as a sequel to Tolkien's 1937 fantasy
novel The Hobbit, but eventually developed into a much larger work. Written in stages between 1937 and 1949, The Lord of the Rings is one of the best - selling
novels ever written, with over 150 million copies sold.
</item 5>

<item 6>
Déagol
Déagol is a fictional character in J. R. R. Tolkien's legendarium. His story is related in "The Fellowship of the Ring", the first of three volumes comprising
Tolkien's most famous novel, "The Lord of the Rings", in the chapter "The Shadow of the Past".
</item 6>

<item 7>
Figwit
Bret McKenzie, half of the musical comedy duo Flight of the Conchords and a Wellington native, first landed a small role as an extra in The Lord of the Rings:
The Fellowship of the Ring. He appears sitting next to Aragorn during the council in Rivendell scene. When it is decided that the Ring must be destroyed, Frodo
offers to take the Ring to Mordor, and Elrond proclaims the formation of the Fellowship of the Ring. The elf was dubbed ``Figwit ''by Tolkien fan Iris Hadad;
after seeing Frodo agree to take the ring, saying`` I will take it'', the film switches to a shot where Figwit can be seen standing on the far right, and
Hadad's initial reaction was ``Frodo is grea... who is THAT?!? ''Later, Hadad corresponded with her university friend Sherry de Andres, and the two created the
first Figwit fan website, www.figwitlives.net, calling him`` Legolas for the thinking woman''.
</item 7>

<item 8>
Aragorn
Aragorn Middle - Earth character Full Name Aragorn II Elessar Telcontar Race Men Gender Male Kingdoms and Cultures Reunited Kingdom Dúnedain House of Isildur
Númenórean Title (s) King of the Reunited Kingdom Birth 1 March, T.A. 2931 Death 1 March, F.A.
</item 8>

<item 9>
Aragorn
2931 Death 1 March, F.A. 120 (age 210) Once Owned Andúril Ring of Barahir Sceptre of Annúminas Notable Aliases Elessar (Elfstone) Telcontar (``Strider '')
Thorongil (`` Eagle of the Star'') Estel (``Hope '') Family Spouse (s) Arwen Parentage Arathorn II and Gilraen; Elrond (foster father) Children Eldarion, at
least two daughters Other Notable Relations Isildur Anárion Elendil Elros Book Appearances The Fellowship of the Ring The Two Towers The Return of the King
Portrayed By Viggo Mortensen Major character in The Fellowship of the Ring The Two Towers The Return of the King Portrayals in adaptations The Lord of the
Rings: The Fellowship of the Ring (film) The Lord of the Rings: The Two Towers (film) The Lord of the Rings: The Return of the King (film)
</item 9>

<item 10>
The Lord of the Rings (film series)
The Lord of the Rings The poster for the series is a montage that features a range of characters and scenes from all three films Directed by Peter Jackson
Produced by Peter Jackson Barrie M. Osborne Fran Walsh Tim Sanders Screenplay by Peter Jackson Fran Walsh Philippa Boyens Stephen Sinclair (The Two Towers)
Based on The Lord of the Rings by J.R.R.
</item 10>
=== END ITEM id=e91351024399dba2 ===

=== ITEM id=4937f3e940079881 ===
Gold sentences and facts:
Sentence 0: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 0.0: Israel is officially the State of Israel.
  Fact 0.1: Israel is a sovereign state in Western Asia.
  Fact 0.2: The name Israel is pronounced /ˈɪzreɪəl/ or /ˈɪzriːəl/.
  Fact 0.3: The Hebrew name of Israel is Yisrā'el.
  Fact 0.4: The Arabic name of Israel is Isrāʼīl.
  Fact 0.5: Israel is situated in the Middle East.
  Fact 0.6: Israel is at the southeastern shore of the Mediterranean Sea.
  Fact 0.7: Israel is on the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 0.8: Israel shares land borders with Lebanon to the north.
  Fact 0.9: Israel shares a land border with Syria in the northeast.
  Fact 0.10: Israel shares a land border with Jordan on the east.
  Fact 0.11: Israel borders the Palestinian territories to the east and west.
  Fact 0.12: The Palestinian territories comprise the West Bank and the Gaza Strip.
  Fact 0.13: The West Bank lies to the east of Israel and the Gaza Strip lies to the west.
  Fact 0.14: The Palestinian territories are claimed by the State of Palestine.
  Fact 0.15: The Palestinian territories are partially controlled by Israel.
  Fact 0.16: Israel shares a land border with Egypt to the southwest.
  Fact 0.17: Israel contains geographically diverse features within its relatively small area.
  Fact 0.18: Israel's financial and technology center is Tel Aviv.
  Fact 0.19: Jerusalem is the self-designated capital of Israel.
  Fact 0.20: Jerusalem is the most populous individual city under the country's governmental administration.
  Fact 0.21: Israeli sovereignty over Jerusalem is internationally unrecognized.
Sentence 1: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 1.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 1.1: The Al Saud, the Saudi royal family, emerged as minor tribal rulers in Najd in central Arabia.
  Fact 1.2: From the mid-18th century, the Al Saud, imbued with the religious zeal of the Wahhabi Islamic movement, became aggressively expansionist.
  Fact 1.3: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 1.4: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 1.5: Abdulaziz's wars of conquest resulted in his establishing the Kingdom of Saudi Arabia in 1930.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 2.3: The Kingdom of Saudi Arabia is north of Yemen.
  Fact 2.4: The Kingdom's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.5: The Kingdom of Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 2.6: Most of the Kingdom of Saudi Arabia's boundaries with the United Arab Emirates, Oman, and the Republic of Yemen are undefined.
  Fact 2.7: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.8: Because the boundaries are undefined, the exact size of the Kingdom of Saudi Arabia remains unknown.
  Fact 2.9: The Saudi government estimates the country at 2,217,949 square kilometres.
  Fact 2.10: Other reputable estimates of the country's size vary between 2,149,690 and 2,240,000 square kilometres.
  Fact 2.11: Less than 1% of the total area of the Kingdom of Saudi Arabia is suitable for cultivation.
  Fact 2.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: Major-General Chaim Herzog (; 17 September 1918 – 17 April 1997) was an Israeli politician, general, lawyer and author who served as the sixth President of Israel between 1983 and 1993. Born in Belfast and raised predominantly in Dublin, the son of Ireland's Chief Rabbi Yitzhak HaLevi Herzog, he emigrated to Mandatory Palestine in 1935 and served in the Haganah Jewish paramilitary group during the 1936–39 Arab revolt. In the British Army during World War II, latterly as an officer, he received the nickname "Vivian" because the British could not pronounce "Chaim". He returned to Palestine after the war and, following the end of the British Mandate and Israel's Declaration of Independence in 1948, operated in the battles for Latrun during the 1948 Arab–Israeli War. He retired from the Israel Defence Forces in 1962 with the rank of Major-General.
  Fact 3.0: Major-General Chaim Herzog was born on 17 September 1918.
  Fact 3.1: Major-General Chaim Herzog died on 17 April 1997.
  Fact 3.2: Chaim Herzog was an Israeli politician, general, lawyer and author.
  Fact 3.3: Chaim Herzog served as the sixth President of Israel between 1983 and 1993.
  Fact 3.4: Chaim Herzog was born in Belfast.
  Fact 3.5: Chaim Herzog was raised predominantly in Dublin.
  Fact 3.6: Chaim Herzog was the son of Ireland's Chief Rabbi Yitzhak HaLevi Herzog.
  Fact 3.7: Chaim Herzog emigrated to Mandatory Palestine in 1935.
  Fact 3.8: Chaim Herzog served in the Haganah Jewish paramilitary group during the 1936–39 Arab revolt.
  Fact 3.9: Chaim Herzog served in the British Army during World War II, latterly as an officer.
  Fact 3.10: Chaim Herzog received the nickname 'Vivian' because the British could not pronounce 'Chaim'.
  Fact 3.11: Chaim Herzog returned to Palestine after the war.
  Fact 3.12: After the end of the British Mandate and Israel's Declaration of Independence in 1948, Chaim Herzog operated in the battles for Latrun during the 1948 Arab–Israeli War.
  Fact 3.13: Chaim Herzog retired from the Israel Defence Forces in 1962 with the rank of Major-General.

Retrieved items:
<item 1>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf of Mexico basin is roughly oval and is approximately 810
nautical miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida
Straits between the U.S. and Cuba, and with the Caribbean Sea (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and
Cuba. With the narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km
(615,000 sq mi). Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion
Imperial gallons, 660 quadrillion US gallons, 2.5 million km or 600,000 cu mi). The Gulf of Mexico is one of the most important offshore petroleum production
regions in the world, comprising one - sixth of the United States' total production.
</item 1>

<item 2>
Iran
Iran (/aɪˈræn/ or i/ɪˈrɑːn/; Persian: Irān – ایران‎‎ [ʔiːˈɾɒːn] ( listen)), also known as Persia (/ˈpɜːrʒə/ or /ˈpɜːrʃə/), officially the Islamic Republic of
Iran (جمهوری اسلامی ایران – Jomhuri ye Eslāmi ye Irān [d͡ʒomhuːˌɾije eslɒːˌmije ʔiːˈɾɒːn]), is a sovereign state in Western Asia. It is bordered to the
northwest by Armenia, the de facto Nagorno-Karabakh Republic, and Azerbaijan; to the north by Kazakhstan and Russia across the Caspian Sea; to the northeast by
Turkmenistan; to the east by Afghanistan and Pakistan; to the south by the Persian Gulf and the Gulf of Oman; and to the west by Turkey and Iraq.
</item 2>

<item 3>
Zubarah
Zubarah (), also referred to as Al Zubarah or Az Zubarah, is a ruined and ancient fort located on the north western coast of the Qatar peninsula in the Al
Shamal municipality, about 105 km from the Qatari capital of Doha. It was founded by Shaikh Muhammed bin Khalifa, the founder father of Al Khalifa royal family
of Bahrain, the main and principal Utub tribe in the first half of the eighteenth century. It was designated a UNESCO World Heritage Site in 2013.
</item 3>

<item 4>
Geology
Some modern scholars, such as Fielding H. Garrison, are of the opinion that the origin of the science of geology can be traced to Persia after the Muslim
conquests had come to an end. Abu al-Rayhan al-Biruni (973–1048 CE) was one of the earliest Persian geologists, whose works included the earliest writings on
the geology of India, hypothesizing that the Indian subcontinent was once a sea. Drawing from Greek and Indian scientific literature that were not destroyed by
the Muslim conquests, the Persian scholar Ibn Sina (Avicenna, 981–1037) proposed detailed explanations for the formation of mountains, the origin of
earthquakes, and other topics central to modern geology, which provided an essential foundation for the later development of the science. In China, the polymath
Shen Kuo (1031–1095) formulated a hypothesis for the process of land formation: based on his observation of fossil animal shells in a geological stratum in a
mountain hundreds of miles from the ocean, he inferred that the land was formed by erosion of the mountains and by deposition of silt.
</item 4>

<item 5>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 5>

<item 6>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 6>

<item 7>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 7>

<item 8>
Al Lith
Al Lith () is a city in the Tihamah region on the coast of the Red Sea south west of the holy city of Mecca. It is the fifth largest city in population in
Makkah Province, and it is one of the large sea ports of the Kingdom of Saudi Arabia on the Red Sea, and Miqat Yalamlam is located north of it. The estimated
population of Al Lith is over 72,000 people.
</item 8>

<item 9>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 9>

<item 10>
Bering Sea
The Bering Sea is separated from the Gulf of Alaska by the Alaska Peninsula. It covers over and is bordered on the east and northeast by Alaska, on the west by
Russian Far East and the Kamchatka Peninsula, on the south by the Alaska Peninsula and the Aleutian Islands and on the far north by the Bering Strait, which
connects the Bering Sea to the Arctic Ocean's Chukchi Sea. Bristol Bay is the portion of the Bering Sea which separates the Alaska Peninsula from mainland
Alaska. The Bering Sea is named for Vitus Bering, a Danish navigator in Russian service, who in 1728 was the first European to systematically explore it,
sailing from the Pacific Ocean northward to the Arctic Ocean.
</item 10>

<item 11>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 11>

<item 12>
Shamal (wind)
A shamal (, 'north') is a northwesterly wind blowing over Iraq and the Persian Gulf states (including Saudi Arabia and Kuwait), often strong during the day, but
decreasing at night. This weather effect occurs anywhere from once to several times a year, mostly in summer but sometimes in winter. The resulting wind
typically creates large sandstorms that impact Iraq, most sand having been picked up from Jordan and Syria.
</item 12>

<item 13>
Al Markada
Al Markada (), also spelled Al Marked or Al Markad, is a locality in Dubai, United Arab Emirates (UAE). Located in western Dubai in Bur Dubai, Al Markada is
bordered to the north by Zabeel and Business Bay, to the south by Nad Al Sheba and Al Quoz and to the east by Bu Kadra. It is bounded to the north by route E 44
(Al Khail Road) and to the south by route D 69 (Muscat Road).
</item 13>

<item 14>
District of Ungava
The District of Ungava was a regional administrative district of Canada's Northwest Territories from 1895 to 1920, although it effectively ceased operation in
1912. It covered the northern portion of what is today Quebec, the interior of Labrador, and the offshore islands to the west and north of Quebec, which are now
part of Nunavut.
</item 14>

<item 15>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 15>

<item 16>
History of Saudi Arabia
For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers
in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist.
Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a
series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
</item 16>

<item 17>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 17>

<item 18>
Iran
Iran has an area of 1,648,195 km2 (636,372 sq mi). Iran lies between latitudes 24° and 40° N, and longitudes 44° and 64° E. Its borders are with Azerbaijan (611
km or 380 mi, with Azerbaijan-Naxcivan exclave, 179 km or 111 mi) and Armenia (35 km or 22 mi) to the north-west; the Caspian Sea to the north; Turkmenistan
(992 km or 616 mi) to the north-east; Pakistan (909 km or 565 mi) and Afghanistan (936 km or 582 mi) to the east; Turkey (499 km or 310 mi) and Iraq (1,458 km
or 906 mi) to the west; and finally the waters of the Persian Gulf and the Gulf of Oman to the south.
</item 18>

<item 19>
Alghanim Industries
Alghanim Industries is one of the largest privately owned companies in the Persian Gulf region, predominantly in Kuwait. A multinational company in outlook with
operations in 40 countries, Alghanim Industries is a multibillion-dollar conglomerate with more than 30 businesses. They also fund projects and provide loans
for non-UAE/Middle East countries. Alghanim Industries claimed that it collected revenues of $2.5 billion in 2009, although has not disclosed its financial
standing since.
</item 19>

<item 20>
The World (archipelago)
The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a
world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from
Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was
originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist
companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
</item 20>
=== END ITEM id=4937f3e940079881 ===

=== ITEM id=c6ae371781585643 ===
Gold sentences and facts:
Sentence 0: Ty Cobb holds the record for highest career batting average with. 366, 9 points higher than Rogers Hornsby who has the second highest average in history at. 358. The record for lowest career batting average for a player with more than 2,500 at - bats belongs to Bill Bergen, a catcher who played from 1901 to 1911 and recorded a. 170 average in 3,028 career at - bats. The modern - era record for highest batting average for a season is held by Napoleon Lajoie, who hit. 426 in 1901, the first year of play for the American League. The modern - era record for lowest batting average for a player that qualified for the batting title is held by Rob Deer, who hit. 179 in 1991. While finishing six plate appearances short of qualifying for the batting title, Adam Dunn of the Chicago White Sox hit. 159 for the 2011 season, twenty points (and 11.2%) lower than the record. The highest batting average for a rookie was. 408 in 1911 by Shoeless Joe Jackson.
  Fact 0.0: Ty Cobb holds the record for highest career batting average, at .366.
  Fact 0.1: Ty Cobb's .366 career average is 9 points higher than Rogers Hornsby's .358, the second highest average in history.
  Fact 0.2: The record for lowest career batting average for a player with more than 2,500 at-bats belongs to Bill Bergen.
  Fact 0.3: Bill Bergen was a catcher who played from 1901 to 1911.
  Fact 0.4: Bill Bergen recorded a .170 average in 3,028 career at-bats.
  Fact 0.5: The modern-era record for highest batting average for a season is held by Napoleon Lajoie.
  Fact 0.6: Napoleon Lajoie hit .426 in 1901, the first year of play for the American League.
  Fact 0.7: The modern-era record for lowest batting average for a player who qualified for the batting title is held by Rob Deer.
  Fact 0.8: Rob Deer hit .179 in 1991.
  Fact 0.9: Adam Dunn of the Chicago White Sox finished six plate appearances short of qualifying for the batting title.
  Fact 0.10: Adam Dunn hit .159 for the 2011 season.
  Fact 0.11: Adam Dunn's .159 was twenty points (and 11.2%) lower than the record.
  Fact 0.12: The highest batting average for a rookie was .408, set in 1911 by Shoeless Joe Jackson.
Sentence 1: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
  Fact 1.0: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio.
  Fact 1.1: The Cleveland Indians compete in Major League Baseball (MLB) as a member club of the American League (AL) Central division.
  Fact 1.2: The Cleveland Indians have played at Progressive Field since a date not stated in the sentence.
  Fact 1.3: The team's spring training facility is Goodyear Ballpark in Goodyear, Arizona.
  Fact 1.4: Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships.
  Fact 1.5: The Indians won World Series championships in 1920 and 1948.
  Fact 1.6: Since 1901, the Indians have won 10 Central Division titles.
  Fact 1.7: Since 1901, the Indians have won six American League pennants.
  Fact 1.8: The Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
Sentence 2: He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988, playing five games for them in the 1989 season.
  Fact 2.0: The Indians released Wilson following the 1986 season.
  Fact 2.1: After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988.
  Fact 2.2: Wilson played five games for the Seattle Mariners in the 1989 season.

Retrieved items:
<item 1>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 1>

<item 2>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 2>

<item 3>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 3>

<item 4>
Batting average
Ty Cobb holds the record for highest career batting average with. 366, 9 points higher than Rogers Hornsby who has the second highest average in history at.
358. The record for lowest career batting average for a player with more than 2,500 at - bats belongs to Bill Bergen, a catcher who played from 1901 to 1911 and
recorded a. 170 average in 3,028 career at - bats. The modern - era record for highest batting average for a season is held by Napoleon Lajoie, who hit. 426 in
1901, the first year of play for the American League. The modern - era record for lowest batting average for a player that qualified for the batting title is
held by Rob Deer, who hit. 179 in 1991. While finishing six plate appearances short of qualifying for the batting title, Adam Dunn of the Chicago White Sox hit.
159 for the 2011 season, twenty points (and 11.2%) lower than the record. The highest batting average for a rookie was. 408 in 1911 by Shoeless Joe Jackson.
</item 4>

<item 5>
Billy Williams
Billy Williams Williams in 2013 Left fielder Born: (1938 - 06 - 15) June 15, 1938 (age 80) Whistler, Alabama Batted: Left Threw: Right MLB debut August 6, 1959,
for the Chicago Cubs Last MLB appearance October 2, 1976, for the Oakland Athletics MLB statistics Batting average. 290 Hits 2,711 Home runs 426 Runs batted in
1,475 Teams Chicago Cubs (1959 -- 1974) Oakland Athletics (1975 -- 1976) Career highlights and awards 6 × All - Star (19622, 1964, 1965, 1968, 1972, 1973) NL
Rookie of the Year (1961) NL batting champion (1972) Chicago Cubs # 26 retired Member of the National Baseball Hall of Fame Induction Vote 85.71% (sixth ballot)
</item 5>

<item 6>
1999 Major League Baseball draft
Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring,
Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe
Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University
of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern
California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett
Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds
Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor
University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville,
</item 6>

<item 7>
List of Major League Baseball all-time leaders in home runs by pitchers
Wes Ferrell holds the all - time Major League Baseball record for home runs hit while playing the position of pitcher. He hit 37 as a pitcher. Baseball Hall of
Famers Bob Lemon and Warren Spahn are tied for second with 35 career home runs apiece. Red Ruffing, Earl Wilson, and Don Drysdale are the only other pitchers to
hit at least 25 home runs. Jack Stivetts hit a total of 35 home runs in his playing career, 21 as a pitcher.
</item 7>

<item 8>
List of Major League Baseball career on-base percentage leaders
Barry Bonds led the National League (NL) in ten seasons, a NL record. Williams also posted the then - highest single - season on - base percentage of. 5528 in
1941, a record that stood for 61 years until Bonds broke it with a. 5817 OBP in 2002. Bonds broke his own record in 2004, setting the current single - season
mark of. 6094.
</item 8>

<item 9>
Batting average
Career records for batting average are usually subject to a minimum qualification of 20 innings played or completed, in order to exclude batsmen who have not
played enough games for their skill to be reliably assessed. Under this qualification, the highest Test batting average belongs to Australia's Sir Donald
Bradman, with 99.94. Given that a career batting average over 50 is exceptional, and that only four other players have averages over 60, this is an outstanding
statistic. The fact that Bradman's average is so far above that of any other cricketer has led several statisticians to argue that, statistically at least, he
was the greatest sportsman in any sport. As at 21 October 2016, Adam Voges of Australia has recorded an average of 72.75 from 27 innings played, but only 20
innings completed.
</item 9>

<item 10>
Lee Smith (baseball)
A native of Jamestown in Bienville Parish in north Louisiana, Smith was scouted by Buck O'Neil and drafted by the Cubs in the 1975 MLB Draft. Smith was an
intimidating figure on the pitcher's mound at 6 feet, 6 inches (1.98 m) and 265 pounds (120 kg) with a 95-mile per hour (150 km/h) fastball. In , Smith set a
National League (NL) record with 47 saves for the St. Louis Cardinals, and was runner-up for the league's Cy Young Award; it was the second of three times he
led the NL in saves, and he later led the American League (AL) once while with the Baltimore Orioles in . He also set the major league career record for games
finished (802), and his 1,022 career games pitched were the third-most in history when he retired; he still holds the team records for career saves for the Cubs
(180), and he also held the Cardinals record (160) until 2006.
</item 10>
=== END ITEM id=c6ae371781585643 ===
