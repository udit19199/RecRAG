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

This file has 4 items.

=== ITEM id=3f4ac09bda51942c ===
Gold sentences and facts:
Sentence 0: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 0.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 0.1: The Al Saud, the Saudi royal family, emerged as minor tribal rulers in Najd in central Arabia.
  Fact 0.2: From the mid-18th century, the Al Saud were imbued with the religious zeal of the Wahhabi Islamic movement.
  Fact 0.3: From the mid-18th century, the Al Saud became aggressively expansionist.
  Fact 0.4: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 0.5: Between 1902 and 1927, Abdulaziz, the Al Saud leader, carried out a series of wars of conquest.
  Fact 0.6: The wars of conquest by Abdulaziz resulted in his establishing the Kingdom of Saudi Arabia in 1930.
Sentence 1: The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
  Fact 1.0: The World, also called The World Islands, is an artificial archipelago of various small islands.
  Fact 1.1: The World islands are constructed in the rough shape of a world map.
  Fact 1.2: The World islands are located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates.
  Fact 1.3: The World islands are composed mainly of sand dredged from Dubai's shallow coastal waters.
  Fact 1.4: The World islands are one of several artificial island developments in Dubai.
  Fact 1.5: The World's developer is Nakheel Properties.
  Fact 1.6: The World project was originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai.
  Fact 1.7: The actual construction of The World was done by two Dutch (joint venture) specialist companies, Van Oord and Boskalis.
  Fact 1.8: The same companies, Van Oord and Boskalis, also created the Palm Jumeirah.
Sentence 2: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 2.0: Israel is a country in the Middle East.
  Fact 2.1: Israel is officially the State of Israel.
  Fact 2.2: Israel is on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea.
  Fact 2.3: Israel has a land border with Lebanon to the north.
  Fact 2.4: Israel has a land border with Syria to the northeast.
  Fact 2.5: Israel has a land border with Jordan on the east.
  Fact 2.6: Israel has land borders with the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 2.7: Israel has a land border with Egypt to the southwest.
  Fact 2.8: The country contains geographically diverse features within its relatively small area.
  Fact 2.9: Israel's economy and technology center is Tel Aviv.
  Fact 2.10: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 2.11: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 2.12: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 2.13: In 2017, 74.7% of Israel's population was Jewish.
  Fact 2.14: In 2017, 20.8% of Israel's population was Arab.
  Fact 2.15: In 2017, 4.5% of Israel's population was other.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 3.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 3.4: The kingdom's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 3.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 3.6: Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.7: Because the boundaries are undefined, the exact size of the country remains unknown.
  Fact 3.8: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.9: The Saudi government estimate of the country's area is 2,217,949 square kilometres.
  Fact 3.10: Other reputable estimates of the country's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 3.11: Less than 1% of the total area is suitable for cultivation.
  Fact 3.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.

Retrieved items:
<item 1>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 1>

<item 2>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 2>

<item 3>
Star of David
The flag of Israel, depicting a blue Star of David on a white background, between two horizontal blue stripes was adopted on October 28, 1948, five months after
the country's establishment. The origins of the flag's design date from the First Zionist Congress in 1897; the flag has subsequently been known as the ``flag
of Zion ''.
</item 3>

<item 4>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 4>

<item 5>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 5>

<item 6>
Route 888 (Israel)
Route 888 is a north-south regional highway in northern Israel. It begins at Beit Tzida junction with Highway 87 and ends at Beit HaMekhes junction with Highway
91.
</item 6>

<item 7>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 7>

<item 8>
The World (archipelago)
The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a
world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from
Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was
originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist
companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
</item 8>

<item 9>
Israel
Since the existence of the earliest Jewish diaspora, many Jews have aspired to return to "Zion" and the "Land of Israel", though the amount of effort that
should be spent towards such an aim was a matter of dispute. The hopes and yearnings of Jews living in exile are an important theme of the Jewish belief system.
After the Jews were expelled from Spain in 1492, some communities settled in Palestine. During the 16th century, Jewish communities struck roots in the Four
Holy Cities—Jerusalem, Tiberias, Hebron, and Safed—and in 1697, Rabbi Yehuda Hachasid led a group of 1,500 Jews to Jerusalem. In the second half of the 18th
century, Eastern European opponents of Hasidism, known as the Perushim, settled in Palestine.
</item 9>

<item 10>
British Empire
The British Mandate of Palestine, where an Arab majority lived alongside a Jewish minority, presented the British with a similar problem to that of India. The
matter was complicated by large numbers of Jewish refugees seeking to be admitted to Palestine following the Holocaust, while Arabs were opposed to the creation
of a Jewish state. Frustrated by the intractability of the problem, attacks by Jewish paramilitary organisations and the increasing cost of maintaining its
military presence, Britain announced in 1947 that it would withdraw in 1948 and leave the matter to the United Nations to solve. The UN General Assembly
subsequently voted for a plan to partition Palestine into a Jewish and an Arab state.
</item 10>

<item 11>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 11>

<item 12>
Hevel Eilot Regional Council
Hevel Eilot Regional Council (, "Mo'atza Azorit Hevel Eilot") is a regional council in the Southern District of Israel, near the city of Eilat. It is the
southernmost regional council in Israel.
</item 12>

<item 13>
Palestinian territories
Palestinian territories and occupied Palestinian territories (OPT or oPt) are terms often used to describe the West Bank (including East Jerusalem) and the Gaza
Strip, which are occupied or otherwise under the control of Israel. Israeli governments have maintained that the area involved is within territorial dispute.
The extent of the territories, while subject to future negotiations, have frequently been defined by the Green Line.
</item 13>

<item 14>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 14>

<item 15>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 15>

<item 16>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 16>

<item 17>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 17>

<item 18>
Geography of Pakistan
Pakistan is bordered by India to the east, Afghanistan to the west and Iran to the southwest while China borders the country in the northeast. The nation is
geopolitically placed within some of the most controversial regional boundaries which share disputes and have many - a-times escalated military tensions between
the nations, e.g., that of Kashmir with India and the Durand Line with Afghanistan. Its western borders include the Khyber Pass and Bolan Pass that have served
as traditional migration routes between Central Eurasia and South Asia.
</item 18>

<item 19>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 19>

<item 20>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 20>
=== END ITEM id=3f4ac09bda51942c ===

=== ITEM id=60c925e86f142b39 ===
Gold sentences and facts:
Sentence 0: Nirbhay (Sanskrit:"Dauntless/Fearless") is a long range, all-weather, subsonic cruise missile designed and developed in India by the Defence Research and Development Organisation. The missile can be launched from multiple platforms and is capable of carrying conventional and nuclear warheads. It is currently under development and undergoing flight trials.
  Fact 0.0: Nirbhay means 'Dauntless/Fearless' in Sanskrit.
  Fact 0.1: Nirbhay is a long range, all-weather, subsonic cruise missile.
  Fact 0.2: Nirbhay was designed and developed in India by the Defence Research and Development Organisation.
  Fact 0.3: The Nirbhay missile can be launched from multiple platforms.
  Fact 0.4: The Nirbhay missile is capable of carrying conventional warheads.
  Fact 0.5: The Nirbhay missile is capable of carrying nuclear warheads.
  Fact 0.6: Nirbhay is currently under development.
  Fact 0.7: Nirbhay is undergoing flight trials.
Sentence 1: Hyderabad's role in the pearl trade has given it the name "City of Pearls" and up until the 18th century, the city was also the only global trading centre for large diamonds. Industrialisation began under the Nizams in the late 19th century, helped by railway expansion that connected the city with major ports. From the 1950s to the 1970s, Indian enterprises, such as Bharat Heavy Electricals Limited (BHEL), Nuclear Fuel Complex (NFC), National Mineral Development Corporation (NMDC), Bharat Electronics (BEL), Electronics Corporation of India Limited (ECIL), Defence Research and Development Organisation (DRDO), Hindustan Aeronautics Limited (HAL), Centre for Cellular and Molecular Biology (CCMB), Centre for DNA Fingerprinting and Diagnostics (CDFD), State Bank of Hyderabad (SBH) and Andhra Bank (AB) were established in the city. The city is home to Hyderabad Securities formerly known as Hyderabad Stock Exchange (HSE), and houses the regional office of the Securities and Exchange Board of India (SEBI). In 2013, the Bombay Stock Exchange (BSE) facility in Hyderabad was forecast to provide operations and transactions services to BSE-Mumbai by the end of 2014. The growth of the financial services sector has helped Hyderabad evolve from a traditional manufacturing city to a cosmopolitan industrial service centre. Since the 1990s, the growth of information technology (IT), IT-enabled services (ITES), insurance and financial institutions has expanded the service sector, and these primary economic activities have boosted the ancillary sectors of trade and commerce, transport, storage, communication, real estate and retail.
  Fact 1.0: Hyderabad's role in the pearl trade has given it the name 'City of Pearls'.
  Fact 1.1: Up until the 18th century, Hyderabad was the only global trading centre for large diamonds.
  Fact 1.2: Industrialisation in Hyderabad began under the Nizams in the late 19th century.
  Fact 1.3: Railway expansion in the late 19th century helped Hyderabad's industrialisation and connected the city with major ports.
  Fact 1.4: From the 1950s to the 1970s, Bharat Heavy Electricals Limited (BHEL) was established in Hyderabad.
  Fact 1.5: From the 1950s to the 1970s, Nuclear Fuel Complex (NFC) was established in Hyderabad.
  Fact 1.6: From the 1950s to the 1970s, National Mineral Development Corporation (NMDC) was established in Hyderabad.
  Fact 1.7: From the 1950s to the 1970s, Bharat Electronics (BEL) was established in Hyderabad.
  Fact 1.8: From the 1950s to the 1970s, Electronics Corporation of India Limited (ECIL) was established in Hyderabad.
  Fact 1.9: From the 1950s to the 1970s, Defence Research and Development Organisation (DRDO) was established in Hyderabad.
  Fact 1.10: From the 1950s to the 1970s, Hindustan Aeronautics Limited (HAL) was established in Hyderabad.
  Fact 1.11: From the 1950s to the 1970s, Centre for Cellular and Molecular Biology (CCMB) was established in Hyderabad.
  Fact 1.12: From the 1950s to the 1970s, Centre for DNA Fingerprinting and Diagnostics (CDFD) was established in Hyderabad.
  Fact 1.13: From the 1950s to the 1970s, State Bank of Hyderabad (SBH) was established in Hyderabad.
  Fact 1.14: From the 1950s to the 1970s, Andhra Bank (AB) was established in Hyderabad.
  Fact 1.15: Hyderabad Securities, formerly known as Hyderabad Stock Exchange (HSE), is in the city.
  Fact 1.16: The regional office of the Securities and Exchange Board of India (SEBI) is in Hyderabad.
  Fact 1.17: In 2013, the Bombay Stock Exchange (BSE) facility in Hyderabad was forecast to provide operations and transactions services to BSE-Mumbai by the end of 2014.
  Fact 1.18: The growth of the financial services sector has helped Hyderabad evolve from a traditional manufacturing city to a cosmopolitan industrial service centre.
  Fact 1.19: Since the 1990s, growth of information technology (IT), IT-enabled services (ITES), insurance and financial institutions has expanded the service sector.
  Fact 1.20: Since the 1990s, these primary economic activities have boosted the ancillary sectors of trade and commerce, transport, storage, communication, real estate and retail.

Retrieved items:
<item 1>
Northrop Corporation
Northrop Corporation was a leading United States aircraft manufacturer from its formation in 1939 until its 1994 merger with Grumman to form Northrop Grumman.
The company is known for its development of the flying wing design, most successfully the B-2 Spirit stealth bomber.
</item 1>

<item 2>
Nirbhay
Nirbhay (Sanskrit:"Dauntless/Fearless") is a long range, all-weather, subsonic cruise missile designed and developed in India by the Defence Research and
Development Organisation. The missile can be launched from multiple platforms and is capable of carrying conventional and nuclear warheads. It is currently
under development and undergoing flight trials.
</item 2>

<item 3>
SPYDER
The SPYDER (Surface-to-air PYthon and DERby) is an Israeli short and medium range mobile air defence system developed by Rafael Advanced Defense Systems with
assistance from Israel Aerospace Industries (IAI). Rafael is the prime contractor and IAI is the major subcontractor for the SPYDER program. This system
achieved a notable milestone in 2005 when missiles were fired against test targets in Shdema, Israel and scored direct hits. Since then, it has been showcased
in multiple military exhibitions throughout the world.
</item 3>

<item 4>
Kh-29
Design started in the late 1970s at the Molniya design bureau in Ukraine on what would be their only air-to-ground munition, but when they moved exclusively to
space work Vympel took over development of the Kh-29. The first firing of the missile took place in 1976 and after extensive trials the Kh-29 was accepted into
service in 1980.
</item 4>

<item 5>
ALARM
The Ministry of Defence received bids for a new anti-radiation missile in late 1982; British Aerospace Dynamics offered ALARM while Texas Instruments teamed
with Lucas Aerospace offered its HARM missile. Defence Secretary Michael Heseltine announced the selection of ALARM on 29 July 1983. The initial order was 750
missiles for the RAF. The selection process was controversial; the battle between the contractors was bitter, the Ministry of Defence favoured ALARM to retain
UK industrial capabilities while the Treasury favoured the cheaper and proven HARM.
</item 5>

<item 6>
Graph query row:
organization: Defence Research and Development Organisation
founding_date: None
</item 6>

<item 7>
Hyderabad
Hyderabad's role in the pearl trade has given it the name "City of Pearls" and up until the 18th century, the city was also the only global trading centre for
large diamonds. Industrialisation began under the Nizams in the late 19th century, helped by railway expansion that connected the city with major ports. From
the 1950s to the 1970s, Indian enterprises, such as Bharat Heavy Electricals Limited (BHEL), Nuclear Fuel Complex (NFC), National Mineral Development
Corporation (NMDC), Bharat Electronics (BEL), Electronics Corporation of India Limited (ECIL), Defence Research and Development Organisation (DRDO), Hindustan
Aeronautics Limited (HAL), Centre for Cellular and Molecular Biology (CCMB), Centre for DNA Fingerprinting and Diagnostics (CDFD), State Bank of Hyderabad (SBH)
and Andhra Bank (AB) were established in the city. The city is home to Hyderabad Securities formerly known as Hyderabad Stock Exchange (HSE), and houses the
regional office of the Securities and Exchange Board of India (SEBI).
</item 7>

<item 8>
ASM-N-5 Gorgon V
The ASM-N-5 Gorgon V was an unpowered air-to-surface missile, developed by the Glenn L. Martin Company during the early 1950s for use by the United States Navy
as a chemical weapon delivery vehicle. Developed from the earlier PTV-N-2 Gorgon IV test vehicle, the program was cancelled without any Gorgon Vs seeing
service.
</item 8>

<item 9>
India and weapons of mass destruction
India Nuclear programme start date 1967 First nuclear weapon test 18 May 1974 First fusion weapon test 11 May 1998 Most recent test 13 May 1998 Largest - yield
test 20 - 60 kt total Number of tests to date 6 Peak stockpile 110 - 120 Current stockpile 110 - 120 Maximum missile range 5,000 - 5,800 km (Agni - V) NPT Party
No Smiling Buddha Declared (Pokhran - II) Disputed (Pokhran - II) 2016 estimate Agni V
</item 9>

<item 10>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 10>
=== END ITEM id=60c925e86f142b39 ===

=== ITEM id=88bd0f75ff6cbff4 ===
Gold sentences and facts:
Sentence 0: Fort Nelson, a historic Hudson's Bay Company trading post, was at the mouth of the Nelson River at Hudson Bay and was a key trading post in the early 18th century. After his pivotal role in establishing the Hudson's Bay Company, Pierre Esprit Radisson, noted French explorer, was chief director of trade at Fort Nelson during one of his sustained periods of service to England. Today, Fort Nelson no longer exists. Port Nelson, the abandoned shipping port, remains on the opposite side of the river mouth on Hudson Bay.
  Fact 0.0: Fort Nelson was a historic Hudson's Bay Company trading post.
  Fact 0.1: Fort Nelson was at the mouth of the Nelson River at Hudson Bay.
  Fact 0.2: Fort Nelson was a key trading post in the early 18th century.
  Fact 0.3: Pierre Esprit Radisson played a pivotal role in establishing the Hudson's Bay Company.
  Fact 0.4: Pierre Esprit Radisson was a noted French explorer.
  Fact 0.5: Pierre Esprit Radisson was chief director of trade at Fort Nelson during one of his sustained periods of service to England.
  Fact 0.6: Fort Nelson no longer exists.
  Fact 0.7: Port Nelson, the abandoned shipping port, remains on the opposite side of the river mouth on Hudson Bay.
Sentence 1: The Kichi Sipi Bridge spans a deep channel of the Nelson River south of Cross Lake, providing the only all-weather road link between eastern Manitoba and the rest of Canada and North America. Its origins are unusual and its technology innovative. At 850 feet, it is the second longest road bridge in Manitoba.
  Fact 1.0: The Kichi Sipi Bridge spans a deep channel of the Nelson River south of Cross Lake.
  Fact 1.1: The Kichi Sipi Bridge provides the only all-weather road link between eastern Manitoba and the rest of Canada and North America.
  Fact 1.2: The Kichi Sipi Bridge has unusual origins.
  Fact 1.3: The Kichi Sipi Bridge has innovative technology.
  Fact 1.4: The Kichi Sipi Bridge is 850 feet long.
  Fact 1.5: The Kichi Sipi Bridge is the second longest road bridge in Manitoba.

Retrieved items:
<item 1>
Tijuana River
The Arroyo de las Palmas, the main tributary of the Tijuana River, flows out of the mountains to the east into the reservoir behind the Abelardo L. Rodríguez
Dam. Downstream from the Rodríguez Dam, water flows through Tijuana in a concrete channel to the international border; there it continues west through the
Tijuana River Valley for a distance of about nine miles to the estuary and then to the Pacific Ocean.
</item 1>

<item 2>
Umchabezi River
The Umchabezi River is a tributary of the Mzingwane River in Beitbridge District and Gwanda District, Zimbabwe. The main dam on the river is Makado Dam, which
supplies water for commercial irrigation.
</item 2>

<item 3>
Nile
The source of the Nile is sometimes considered to be Lake Victoria, but the lake has feeder rivers of considerable size. The Kagera River, which flows into Lake
Victoria near the Tanzanian town of Bukoba, is the longest feeder, although sources do not agree on which is the longest tributary of the Kagera and hence the
most distant source of the Nile itself. It is either the Ruvyironza, which emerges in Bururi Province, Burundi, or the Nyabarongo, which flows from Nyungwe
Forest in Rwanda. The two feeder rivers meet near Rusumo Falls on the Rwanda - Tanzania border.
</item 3>

<item 4>
Kichi Sipi Bridge
The Kichi Sipi Bridge spans a deep channel of the Nelson River south of Cross Lake, providing the only all-weather road link between eastern Manitoba and the
rest of Canada and North America. Its origins are unusual and its technology innovative. At 850 feet, it is the second longest road bridge in Manitoba.
</item 4>

<item 5>
Bridge of the Gods (land bridge)
The Bridge of the Gods was a natural dam created by the Bonneville Slide, a major landslide that dammed the Columbia River near present-day Cascade Locks,
Oregon in the Pacific Northwest of the United States. The river eventually breached the bridge and washed much of it away, but the event is remembered in local
legends of the Native Americans as the "Bridge of the Gods".
</item 5>

<item 6>
Bridge of Sighs
The Bridge of Sighs (Italian: Ponte dei Sospiri) is a bridge located in Venice, northern Italy. The enclosed bridge is made of white limestone, has windows with
stone bars, passes over the Rio di Palazzo, and connects the New Prison (Prigioni Nuove) to the interrogation rooms in the Doge's Palace. It was designed by
Antonio Contino (whose uncle Antonio da Ponte had designed the Rialto Bridge) and was built in 1600.
</item 6>

<item 7>
List of crossings of the Kiskiminetas River
This is a complete list of bridges and dams that span the Kiskiminetas River from its confluence at the Conemaugh River and Loyalhanna Creek to its mouth at the
Allegheny River.
</item 7>

<item 8>
Montana
Montana contains thousands of named rivers and creeks, 450 miles (720 km) of which are known for "blue-ribbon" trout fishing. Montana's water resources provide
for recreation, hydropower, crop and forage irrigation, mining, and water for human consumption. Montana is one of few geographic areas in the world whose
rivers form parts of three major watersheds (i.e. where two continental divides intersect). Its rivers feed the Pacific Ocean, the Gulf of Mexico, and Hudson
Bay. The watersheds divide at Triple Divide Peak in Glacier National Park.
</item 8>

<item 9>
Marquette–Joliet Bridge
The Marquette–Joliet Bridge is a bridge crossing the Mississippi River, connecting Marquette, Iowa and Prairie du Chien, Wisconsin. Local residents refer to the
bridge as the Prairie Bridge or the Marquette Bridge; both terms are used equally.
</item 9>

<item 10>
Mount Kipp
Mount Kipp () is located in the Lewis Range, Glacier National Park in the U.S. state of Montana. Immediately east of the summit lies the retreating Chaney
Glacier. Mount Kipp is situated along the Continental Divide.
</item 10>

<item 11>
Pawnee River
The Pawnee River is a river in southwestern Kansas in the United States, about long. It is a tributary of the Arkansas River, which in turn is a branch of the
Mississippi River.
</item 11>

<item 12>
Piaçaca River
Piaçaca River is a river of Amapá state in Brazil. It is a tributary of the Vila Nova River which in turn is part of the Amazon River basin.
</item 12>

<item 13>
Mzingwane River
The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort
Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the
mouth of the Bubye River.
</item 13>

<item 14>
Klehini River
The Klehini River is about long from its source in British Columbia to its mouth at the Chilkat River, of which it is the largest tributary. The Klehini River
is renowned for its salmon runs, its biannual congregation of bald eagles—the second largest in the Haines area after the Chilkat River's Council Grounds—and
for the Klehini Falls. The Klehini also delineates the northern boundary of the Chilkat Range.
</item 14>

<item 15>
Kiewa River
The river rises near Clover Power Station, on the slopes of Mount Bogong, the highest mountain in Victoria at . The main river is formed by the confluence of
the Kiewa River East branch and West Kiewa River. The Kiewa River flows generally north northwest, joined by eleven minor tributaries, towards its confluence
with the Murray River, southeast of Albury and east of Wodonga. The main river descends over its course, sedately through cleared farming country downstream of
Mount Beauty; while the West Kiewa River descends over its course, in near-pristine ash and peppermint forest country where the flow is swift, upstream of the
town of Mount Beauty.
</item 15>

<item 16>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 16>

<item 17>
Wami Bridge
Wami Bridge is a bridge in Tanzania that crosses the Wami River. It lies on the A14 highway between Chalinze and Segera junctions.
</item 17>

<item 18>
Ishikari River
It originates from Mount Ishikari in the Daisetsuzan Volcanic Group and flows through Asahikawa and Sapporo. Major tributaries of the river include the
Chūbetsu, Uryū, Sorachi and Toyohira rivers. Until 40,000 years ago, it flowed into the Pacific Ocean near Tomakomai. Lava from the volcanic Shikotsu mountains
dammed the river and moved its mouth to the Ishikari Bay.
</item 18>

<item 19>
Dolores River
The Dolores River is a tributary of the Colorado River, approximately long, in the U.S. states of Colorado and Utah. The river drains a rugged and arid region
of the Colorado Plateau west of the San Juan Mountains. Its name derives from the Spanish "El Rio de Nuestra Señora de Dolores", River of Our Lady of Sorrows.
The river was explored and possibly named by Juan Maria Antonio Rivera during a 1765 expedition from Santa Fe.
</item 19>

<item 20>
Congo River
The sources of the Congo are in the highlands and mountains of the East African Rift, as well as Lake Tanganyika and Lake Mweru, which feed the Lualaba River,
which then becomes the Congo below Boyoma Falls. The Chambeshi River in Zambia is generally taken as the source of the Congo in line with the accepted practice
worldwide of using the longest tributary, as with the Nile River.
</item 20>
=== END ITEM id=88bd0f75ff6cbff4 ===

=== ITEM id=a827eb3d6cd3e835 ===
Gold sentences and facts:
Sentence 0: Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not participate in the 1952 Games.
  Fact 0.0: Thirty nations sent competitors to the Winter Games.
  Fact 0.1: The number of nations sending competitors was the highest number of participants at a Winter Games.
  Fact 0.2: New Zealand took part in the Winter Olympic Games for the first time.
  Fact 0.3: Portugal took part in the Winter Olympic Games for the first time.
  Fact 0.4: Australia returned after a 16-year absence.
  Fact 0.5: Germany returned after a 16-year absence.
  Fact 0.6: Japan returned after a 16-year absence.
  Fact 0.7: South Korea competed in 1948 but did not participate in the 1952 Games.
  Fact 0.8: Liechtenstein competed in 1948 but did not participate in the 1952 Games.
  Fact 0.9: Turkey competed in 1948 but did not participate in the 1952 Games.
Sentence 1: The history of New Zealand dates back at least 700 years to when it was discovered and settled by Polynesians, who developed a distinct Māori culture centred on kinship links and land. The first European explorer to sight New Zealand was Dutch navigator Abel Tasman on 13 December 1642. The Dutch were also the first non-natives to explore and chart New Zealand's coastline. Captain James Cook, who reached New Zealand in October 1769 on the first of his three voyages, was the first European explorer to circumnavigate and map New Zealand. From the late 18th century, the country was regularly visited by explorers and other sailors, missionaries, traders and adventurers. In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs, bringing New Zealand into the British Empire and giving Māori the same rights as British subjects. There was extensive British settlement throughout the rest of the century and into the early part of the next century. War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā (European) ownership, and most Māori subsequently became impoverished.
  Fact 1.0: The history of New Zealand dates back at least 700 years.
  Fact 1.1: New Zealand was discovered and settled by Polynesians.
  Fact 1.2: The Polynesians who settled New Zealand developed a distinct Māori culture centred on kinship links and land.
  Fact 1.3: The first European explorer to sight New Zealand was Dutch navigator Abel Tasman.
  Fact 1.4: Abel Tasman sighted New Zealand on 13 December 1642.
  Fact 1.5: The Dutch were the first non-natives to explore and chart New Zealand's coastline.
  Fact 1.6: Captain James Cook reached New Zealand in October 1769 on the first of his three voyages.
  Fact 1.7: Captain James Cook was the first European explorer to circumnavigate and map New Zealand.
  Fact 1.8: From the late 18th century, the country was regularly visited by explorers and other sailors, missionaries, traders and adventurers.
  Fact 1.9: In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs.
  Fact 1.10: The Treaty of Waitangi brought New Zealand into the British Empire.
  Fact 1.11: The Treaty of Waitangi gave Māori the same rights as British subjects.
  Fact 1.12: There was extensive British settlement throughout the rest of the 19th century.
  Fact 1.13: There was extensive British settlement into the early part of the 20th century.
  Fact 1.14: War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā (European) ownership.
  Fact 1.15: Most Māori subsequently became impoverished.
Sentence 2: The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
  Fact 2.0: The Book Thief is a 2013 World War II war drama film.
  Fact 2.1: The Book Thief was directed by Brian Percival.
  Fact 2.2: The Book Thief stars Geoffrey Rush, Emily Watson, and Sophie Nélisse.
  Fact 2.3: The Book Thief is based on the 2005 novel The Book Thief by Markus Zusak.
  Fact 2.4: Michael Petroni adapted the Book Thief film.
  Fact 2.5: The film is about a young girl living with her adoptive German family during the Nazi era.
  Fact 2.6: The girl is taught to read by her kind-hearted foster father.
  Fact 2.7: The girl begins borrowing books and sharing them with the Jewish refugee sheltered by her foster parents in their home.
  Fact 2.8: The film features a musical score by Oscar-winning composer John Williams.
Sentence 3: The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
  Fact 3.0: The Messenger is a 2002 novel by Markus Zusak.
  Fact 3.1: The Messenger won the 2003 Children's Book Council of Australia Book of the Year Award.

Retrieved items:
<item 1>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 1>

<item 2>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 2>

<item 3>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 3>

<item 4>
Huguenots
One of the most prominent Huguenot refugees in the Netherlands was Pierre Bayle. He started teaching in Rotterdam, where he finished writing and publishing his
multi-volume masterpiece, Historical and Critical Dictionary. It became one of the 100 foundational texts of the US Library of Congress. Some Huguenot
descendants in the Netherlands may be noted by French family names, although they typically use Dutch given names. Due to the Huguenots' early ties with the
leadership of the Dutch Revolt and their own participation, some of the Dutch patriciate are of part-Huguenot descent. Some Huguenot families have kept alive
various traditions, such as the celebration and feast of their patron Saint Nicolas, similar to the Dutch Sint Nicolaas (Sinterklaas) feast.
</item 4>

<item 5>
New Netherland
On August 27, 1664, four English frigates led by Richard Nicolls sailed into New Amsterdam's harbor and demanded New Netherland's surrender. They met no
resistance because numerous citizens' requests had gone unheeded for protection by a suitable Dutch garrison against ``the deplorable and tragic massacres ''by
the natives. That lack of adequate fortification, ammunition, and manpower made New Amsterdam defenseless, as well as the indifference from the West India
Company to previous pleas for reinforcement of men and ships against`` the continual troubles, threats, encroachments and invasions of the English neighbors.''
Stuyvesant negotiated successfully for good terms from his ``too powerful enemies ''. In the Articles of Transfer, he and his council secured the principle of
religious tolerance in Article VIII, which assured that New Netherlanders`` shall keep and enjoy the liberty of their consciences in religion'' under English
rule. The Articles were largely observed in New Amsterdam and the Hudson River Valley, but they were immediately violated by the English along the Delaware
River, where pillaging, looting, and arson were undertaken under the orders of English officer Sir Robert Carr, Kt.
</item 5>

<item 6>
The Book Thief (film)
The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based
on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during
the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered
by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
</item 6>

<item 7>
The Diary of a Young Girl
The Diary of a Young Girl, also known as The Diary of Anne Frank, is a book of the writings from the Dutch language diary kept by Anne Frank while she was in
hiding for two years with her family during the Nazi occupation of the Netherlands. The family was apprehended in 1944, and Anne Frank died of typhus in the
Bergen - Belsen concentration camp in 1945. The diary was retrieved by Miep Gies, who gave it to Anne's father, Otto Frank, the family's only known survivor,
just after the war was over. The diary has since been published in more than 60 languages.
</item 7>

<item 8>
Dutch language
Until roughly the 16th century, speakers of all the varieties of the West Germanic languages from the mouth of the Rhine to the Alps had been accustomed to
refer to their native speech as Dietsch, (Neder)duyts or some other cognate of theudisk. This let inevitably to confusion since similar terms referred to
different languages. Therefore, in the 16th century, a differentiation took place. Owing to Dutch commercial and colonial rivalry in the 16th and 17th
centuries, the English term came to refer exclusively to the Dutch. A notable exception is Pennsylvania Dutch, which is a West Central German variety called
Deitsch by its speakers. Jersey Dutch, on the other hand, as spoken until the 1950s in New Jersey, is a Dutch-based creole.
</item 8>

<item 9>
Huguenots
After the revocation of the Edict of Nantes, the Dutch Republic received the largest group of Huguenot refugees, an estimated total of 75,000 to 100,000 people.
Amongst them were 200 clergy. Many came from the region of the Cévennes, for instance, the village of Fraissinet-de-Lozère. This was a huge influx as the entire
population of the Dutch Republic amounted to ca. 2 million at that time. Around 1700, it is estimated that nearly 25% of the Amsterdam population was
Huguenot.[citation needed] In 1705, Amsterdam and the area of West Frisia were the first areas to provide full citizens rights to Huguenot immigrants, followed
by the Dutch Republic in 1715. Huguenots intermarried with Dutch from the outset.
</item 9>

<item 10>
Amsterdam
In the 16th century, the Dutch rebelled against Philip II of Spain and his successors. The main reasons for the uprising were the imposition of new taxes, the
tenth penny, and the religious persecution of Protestants by the newly introduced Inquisition. The revolt escalated into the Eighty Years' War, which ultimately
led to Dutch independence. Strongly pushed by Dutch Revolt leader William the Silent, the Dutch Republic became known for its relative religious tolerance. Jews
from the Iberian Peninsula, Huguenots from France, prosperous merchants and printers from Flanders, and economic and religious refugees from the
Spanish-controlled parts of the Low Countries found safety in Amsterdam. The influx of Flemish printers and the city's intellectual tolerance made Amsterdam a
centre for the European free press.
</item 10>
=== END ITEM id=a827eb3d6cd3e835 ===
