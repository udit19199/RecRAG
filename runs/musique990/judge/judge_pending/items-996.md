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

=== ITEM id=dd4bc9f13bb466fc ===
Gold sentences and facts:
Sentence 0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 0.0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission.
  Fact 0.1: The Indonesia–Timor Leste Commission on Truth and Friendship was established jointly by the governments of Indonesia and East Timor.
  Fact 0.2: The commission was established in August 2005.
  Fact 0.3: The commission was officially created to investigate acts of violence that occurred around the 1999 independence referendum held in East Timor.
  Fact 0.4: The commission sought to find the 'conclusive truth' behind those events.
  Fact 0.5: The commission held private hearings and document reviews.
  Fact 0.6: The commission handed in its final report on July 15, 2008.
  Fact 0.7: The commission gave its final report to the presidents of both nations.
  Fact 0.8: The final report was fully endorsed by Indonesian President Susilo Bambang Yudhoyono.
  Fact 0.9: The final report provided the first acknowledgement by the government of Indonesia of human rights violations committed by state institutions in Timor.
  Fact 0.10: The commission is notable for being the first modern truth commission to be bilateral.
Sentence 1: Jenggawah District is a district in southern Jember Regency, Indonesia which has a small hill in the center of district.
  Fact 1.0: Jenggawah District is a district in southern Jember Regency, Indonesia.
  Fact 1.1: Jenggawah District has a small hill in the center of the district.
Sentence 2: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 2.0: The Democratic Republic of Timor-Leste's Tetum name is Repúblika Demokrátika Timór Lorosa'e.
  Fact 2.1: The Democratic Republic of Timor-Leste's Portuguese name is República Democrática de Timor-Leste.
  Fact 2.2: The motto is Unidade, Acção, Progresso (Portuguese) or Unidade, Asaun, Progresu (Tetum), meaning 'Unity, Action, Progress' in English.
  Fact 2.3: The anthem is Pátria, meaning 'Fatherland' in English.
  Fact 2.4: The capital and largest city is Dili.
  Fact 2.5: Dili is located at 8°20′S 125°20′E (8.34°S 125.34°E).
  Fact 2.6: The official languages are Tetum and Portuguese.
  Fact 2.7: There are 15 national languages: Atauru, Baikeno, Bekais, Bunak, Fataluku, Galoli, Habun, Idalaka, Kawaimina, Kemak, Makalero, Makasae, Makuva, Mambai, and Tokodede.
  Fact 2.8: In 2010, 96.9% of the religion was Roman Catholic and 3.1% were other religions.
  Fact 2.9: The demonyms are East Timorese, Timorese, and Maubere (informal).
  Fact 2.10: The government is a unitary semi-presidential constitutional republic.
  Fact 2.11: The President is Francisco Guterres.
  Fact 2.12: The Prime Minister is Mari Alkatiri.
  Fact 2.13: The legislature is the National Parliament.
  Fact 2.14: Formation began with Portuguese Timor in the 16th century.
  Fact 2.15: Independence was declared on 28 November 1975.
  Fact 2.16: Timor-Leste was annexed by Indonesia on 17 July 1976.
  Fact 2.17: Timor-Leste was administered by UNTAET from 25 October 1999.
  Fact 2.18: Independence was restored on 20 May 2002.
  Fact 2.19: The total area is 15,410 km² (5,950 sq mi), ranked 154th.
  Fact 2.20: The water percentage of the area is negligible.
  Fact 2.21: The 2015 census population was 1,167,242.
  Fact 2.22: The density is 78 per km² (202.0 per sq mi).
  Fact 2.23: The 2017 estimate of total GDP (PPP) is $4.567 billion.
  Fact 2.24: The 2017 estimate of per capita GDP (PPP) is $5,479, ranked 148th.
  Fact 2.25: The 2014 estimate of total nominal GDP is $2.498 billion.
  Fact 2.26: The 2014 estimate of per capita nominal GDP is $3,330.
  Fact 2.27: The HDI in 2015 was 0.605, medium, ranked 133rd.
  Fact 2.28: The currency is the United States Dollar (USD).
  Fact 2.29: The time zone is UTC+9.
  Fact 2.30: The country drives on the left.
  Fact 2.31: The calling code is +670.
  Fact 2.32: The ISO 3166 code is TL.
  Fact 2.33: The internet TLD is .tl.
  Fact 2.34: The website is timor-leste.gov.tl.
  Fact 2.35: Fifteen further national languages are recognised by the Constitution.
  Fact 2.36: Centavo coins are also used.
  Fact 2.37: .tp has been phased out.

Retrieved items:
<item 1>
Brunei
Brunei ( ), officially the Nation of Brunei, the Abode of Peace (, Jawi: ), is a country located on the north coast of the island of Borneo in Southeast Asia.
Apart from its coastline with the South China Sea, the country is completely surrounded by the Malaysian state of Sarawak. It is separated into two parts by the
Sarawak district of Limbang. Brunei is the only sovereign state completely on the island of Borneo; the remainder of the island's territory is divided between
the nations of Malaysia and Indonesia. Brunei's population was in .
</item 1>

<item 2>
Territory of Papua
In 1949, the Territory and the Territory of New Guinea were established in an administrative union by the name of the Territory of Papua and New Guinea. That
administrative union was renamed as Papua New Guinea in 1971. Notwithstanding that it was part of an administrative union, the Territory of Papua at all times
retained a distinct legal status and identity; it was a Possession of the Crown whereas the Territory of New Guinea was initially a League of Nations mandate
territory and subsequently a United Nations trust territory. This important legal and political distinction remained until the advent of the Independent State
of Papua New Guinea in 1975.
</item 2>

<item 3>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 3>

<item 4>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 4>

<item 5>
Jenggawah, Jember
Jenggawah District is a district in southern Jember Regency, Indonesia which has a small hill in the center of district.
</item 5>

<item 6>
Namibia
The Namibian Constitution adopted in February 1990 incorporated protection for human rights, compensation for state expropriations of private property, an
independent judiciary and an executive presidency (the constituent assembly became the national assembly). The country officially became independent on 21 March
1990. Sam Nujoma was sworn in as the first President of Namibia watched by Nelson Mandela (who had been released from prison the previous month) and
representatives from 147 countries, including 20 heads of state. Walvis Bay was ceded to Namibia in 1994 upon the end of Apartheid in South Africa.[citation
needed]
</item 6>

<item 7>
Central African Republic
In the Ubangi-Shari Territorial Assembly election in 1957, MESAN captured 347,000 out of the total 356,000 votes, and won every legislative seat, which led to
Boganda being elected president of the Grand Council of French Equatorial Africa and vice-president of the Ubangi-Shari Government Council. Within a year, he
declared the establishment of the Central African Republic and served as the country's first prime minister. MESAN continued to exist, but its role was limited.
After Boganda's death in a plane crash on 29 March 1959, his cousin, David Dacko, took control of MESAN and became the country's first president after the CAR
had formally received independence from France. Dacko threw out his political rivals, including former Prime Minister and Mouvement d'évolution démocratique de
l'Afrique centrale (MEDAC), leader Abel Goumba, whom he forced into exile in France. With all opposition parties suppressed by November 1962, Dacko declared
MESAN as the official party of the state.
</item 7>

<item 8>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 8>

<item 9>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 9>

<item 10>
Myanmar
For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the
world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human
rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government
was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the
government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and
has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya
minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military
rule.
</item 10>
=== END ITEM id=dd4bc9f13bb466fc ===

=== ITEM id=60fbd9eedd74f6bc ===
Gold sentences and facts:
Sentence 0: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 0.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 0.1: The Al Saud, the Saudi royal family, emerged as minor tribal rulers in Najd in central Arabia.
  Fact 0.2: From the mid-18th century, the Al Saud were imbued with the religious zeal of the Wahhabi Islamic movement.
  Fact 0.3: From the mid-18th century, the Al Saud became aggressively expansionist.
  Fact 0.4: Over the following 150 years, the extent of Al Saud territory fluctuated.
  Fact 0.5: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 0.6: These wars resulted in Abdulaziz establishing the Kingdom of Saudi Arabia in 1930.
Sentence 1: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 1.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 1.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 1.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea, north of Yemen.
  Fact 1.3: The kingdom's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 1.4: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 1.5: Most of the kingdom's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 1.6: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 1.7: Because the boundaries are undefined, the exact size of the kingdom remains unknown.
  Fact 1.8: The Saudi government estimates the kingdom's area at 2,217,949 square kilometres.
  Fact 1.9: Other reputable estimates vary between 2,149,690 and 2,240,000 square kilometres.
  Fact 1.10: Less than 1% of the total area is suitable for cultivation.
  Fact 1.11: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 2: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 2.0: Israel, officially the State of Israel, is a country in the Middle East.
  Fact 2.1: Israel is on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea.
  Fact 2.2: Israel has land borders with Lebanon to the north.
  Fact 2.3: Israel has a land border with Syria to the northeast.
  Fact 2.4: Israel has a land border with Jordan on the east.
  Fact 2.5: Israel has land borders with the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 2.6: Israel has a land border with Egypt to the southwest.
  Fact 2.7: The country contains geographically diverse features within its relatively small area.
  Fact 2.8: Israel's economy and technology center is Tel Aviv.
  Fact 2.9: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 2.10: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 2.11: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 2.12: Of Israel's population in 2017, 74.7% were Jewish, 20.8% Arab and 4.5% others.
Sentence 3: According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict between the Persian Gulf neighbors.
  Fact 3.0: According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer.
  Fact 3.1: The ceasefire ended the eight-year conflict between the Persian Gulf neighbors.

Retrieved items:
<item 1>
1948 Arab–Israeli War
On 15 May 1948, the ongoing civil war transformed into an inter-state conflict between Israel and the Arab states, following the Israeli Declaration of
Independence the previous day. A combined invasion by Egypt, Jordan and Syria, together with expeditionary forces from Iraq, entered Palestine -- Jordan having
declared privately to Yishuv emissaries on 2 May that it would abide by a decision not to attack the Jewish state. The invading forces took control of the Arab
areas and immediately attacked Israeli forces and several Jewish settlements. The 10 months of fighting, interrupted by several truce periods, took place mostly
on the former territory of the British Mandate and for a short time also in the Sinai Peninsula and southern Lebanon.
</item 1>

<item 2>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 2>

<item 3>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 3>

<item 4>
Operation Praying Mantis
According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict
between the Persian Gulf neighbors.
</item 4>

<item 5>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 5>

<item 6>
Gulf War
The Gulf War (2 August 1990 -- 28 February 1991), codenamed Operation Desert Shield (2 August 1990 -- 17 January 1991) for operations leading to the buildup of
troops and defence of Saudi Arabia and Operation Desert Storm (17 January 1991 -- 28 February 1991) in its combat phase, was a war waged by coalition forces
from 35 nations led by the United States against Iraq in response to Iraq's invasion and annexation of Kuwait.
</item 6>

<item 7>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 7>

<item 8>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 8>

<item 9>
Israel
On 11 March 1978, a PLO guerilla raid from Lebanon led to the Coastal Road Massacre. Israel responded by launching an invasion of southern Lebanon to destroy
the PLO bases south of the Litani River. Most PLO fighters withdrew, but Israel was able to secure southern Lebanon until a UN force and the Lebanese army could
take over. The PLO soon resumed its policy of attacks against Israel. In the next few years, the PLO infiltrated the south and kept up a sporadic shelling
across the border. Israel carried out numerous retaliatory attacks by air and on the ground.
</item 9>

<item 10>
Military history of the United States
The Persian Gulf War was a conflict between Iraq and a coalition force of 34 nations led by the United States. The lead up to the war began with the Iraqi
invasion of Kuwait in August 1990 which was met with immediate economic sanctions by the United Nations against Iraq. The coalition commenced hostilities in
January 1991, resulting in a decisive victory for the U.S. led coalition forces, which drove Iraqi forces out of Kuwait with minimal coalition deaths. Despite
the low death toll, over 180,000 US veterans would later be classified as "permanently disabled" according to the US Department of Veterans Affairs (see Gulf
War Syndrome). The main battles were aerial and ground combat within Iraq, Kuwait and bordering areas of Saudi Arabia. Land combat did not expand outside of the
immediate Iraq/Kuwait/Saudi border region, although the coalition bombed cities and strategic targets across Iraq, and Iraq fired missiles on Israeli and Saudi
cities.
</item 10>
=== END ITEM id=60fbd9eedd74f6bc ===

=== ITEM id=12f30120a16984c3 ===
Gold sentences and facts:
Sentence 0: While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
  Fact 0.0: While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists.
  Fact 0.1: Throughout this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become successful thanks to a ballad heavy sound.
  Fact 0.2: Much as some hot AC and modern rock artists have crossed over into each other, soft AC has crossed with country music in this decade.
  Fact 0.3: Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
Sentence 1: Closer is the second studio album by vocalist Josh Groban, released in November 2003. Much like his first studio album, half of this album's songs are sung in English, with the remainder sung in various other languages (Italian, Spanish and French). "Closer" was the top selling classical album of the 2000s in the US, according to Nielsen SoundScan.
  Fact 1.0: 'Closer' is the second studio album by vocalist Josh Groban, released in November 2003.
  Fact 1.1: Much like his first studio album, half of the songs on 'Closer' are sung in English.
  Fact 1.2: The remainder of the songs on 'Closer' are sung in various other languages (Italian, Spanish and French).
  Fact 1.3: 'Closer' was the top selling classical album of the 2000s in the US, according to Nielsen SoundScan.

Retrieved items:
<item 1>
Roberta Flack
On her own, Flack scored her second # 1 hit in 1973, ``Killing Me Softly with His Song ''written by Charles Fox and Norman Gimbel, and originally performed by
Lori Lieberman. It was awarded both Record of the Year and Best Pop Vocal Performance, Female at the 1974 Grammy Awards. Its parent album was Flack's biggest -
selling disc, eventually earning double platinum certification. In 1974, Flack released`` Feel Like Makin 'Love,'' which became her third and final # 1 hit to
date on the Hot 100. That same year, Flack sang the lead on a Sherman Brothers song called ``Freedom '', which featured prominently at the opening and closing
of the movie Huckleberry Finn.
</item 1>

<item 2>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 2>

<item 3>
Classical music
Some "popular" genre musicians have had significant classical training, such as Billy Joel, Elton John, the Van Halen brothers, Randy Rhoads and Ritchie
Blackmore. Moreover, formal training is not unique to the classical genre. Many rock and pop musicians have completed degrees in commercial music programs such
as those offered by the Berklee College of Music and many jazz musicians have completed degrees in music from universities with jazz programs, such as the
Manhattan School of Music and McGill University.
</item 3>

<item 4>
WAGF-FM
WAGF-FM (101.3 FM, "101.3 The Touch") is a radio station broadcasting an Urban Adult Contemporary music format. Licensed to Dothan, Alabama, United States, the
station is currently owned by Wilson Broadcasting Co., Inc.
</item 4>

<item 5>
Barry Manilow discography
Barry Manilow is an American singer–songwriter, musician, arranger, producer, and conductor. His discography consists of 31 studio albums, 6 live albums, 17
compilation albums, and 57 singles. His first album, "Barry Manilow", was released in 1973. He is best known for such recordings as "Mandy", "Can't Smile
Without You", and "Copacabana (At the Copa)". To date, he has sold more than 80 million records worldwide, making him one of the best selling recording artists
of all time.
</item 5>

<item 6>
KELO-FM
KELO-FM (101.9 FM) is a radio station in Sioux Falls, South Dakota, airing an adult contemporary music format. At 92.5 FM, KELO-FM was one of the first FM radio
stations in South Dakota. It broadcasts from KELO-TV's 2000 foot tower. The station is owned by Duey E. Wright, through licensee Midwest Communications, Inc.
</item 6>

<item 7>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 7>

<item 8>
Sunset Man
Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just
Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole
Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
</item 8>

<item 9>
WRVF
WRVF (101.5 FM, "101.5 The River") is an American adult contemporary music formatted radio station in Toledo, Ohio, owned by iHeartMedia, Inc. (formerly Clear
Channel Communications). The station boasts a signal that covers most of northwestern Ohio and southeastern Michigan and can be heard well in parts of the
Detroit area. The station is audible as far north as Sterling Heights, Michigan, as far east as Sandusky, Ohio, westward almost to the Indiana state line, and
almost as far south as Lima, Ohio. The 101.5 frequency has featured some form of soft music format for decades, evolving from easy listening into mainstream AC.
</item 9>

<item 10>
Bryton James
Bryton Eric McClure (born August 17, 1986), also credited as Bryton James and Bryton, is an American actor, voice artist and singer. As a child actor, he played
Richie Crawford on the ABC / CBS sitcom, Family Matters. He currently plays Devon Hamilton on the CBS soap opera The Young and the Restless.
</item 10>

<item 11>
Adult contemporary music
While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout
this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become
successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with
country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
</item 11>

<item 12>
Atomic Playboys
Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus
tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by
surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
</item 12>

<item 13>
Gavin Bradley
Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto who has worked with artists like Nelly Furtado, Tori Amos and Jane
Siberry. Fusing acoustic and electronic elements, his work is identifiable for its signature "warm" piano sound and live strings mixed with filtered
synthesizers and other electronic manipulations . Besides production, Bradley is a solo recording artist. His debut album 'Deep Freeze' was released on UMI
Records in 2006.
</item 13>

<item 14>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 14>

<item 15>
Beyoncé
The album earned Beyoncé a then record - tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance
for`` Dangerously in Love 2'', Best R&B Song and Best Rap / Sung Collaboration for ``Crazy in Love '', and Best R&B Performance by a Duo or Group with Vocals
for`` The Closer I Get to You'' with Luther Vandross. During the ceremony, she performed with Prince.
</item 15>

<item 16>
Just Be Free
Just Be Free is a demo album released by Warlock Records featuring music recorded by American singer Christina Aguilera. After finishing her run on "The New
Mickey Mouse Club", a then fifteen-year-old Aguilera began recording the album with New Jersey-based producers Roberts Alleca and Michael Brown. The pair gave
Aguilera the opportunity to use a recording studio and presented her with demo music with the understanding that they could use the material for their own
purpose, but also claiming they would not commercially release the recordings. Musically, the album consisted of dance style tracks as well as ballads, and saw
Aguilera performing in Spanish language songs. The record was conceived to showcase Aguilera's vocals in an effort to reach out to record labels, a venture
which actually backfired after the recordings were not very well received among critics. Six years after the completion of the album and Aguilera had achieved
mainstream success, Brown and Allecca released the record and "Just Be Free" has sold over 128,000 copies in the United States.
</item 16>

<item 17>
American Idol
David Archuleta's performance of John Lennon's "Imagine" was considered by many as one of the best of the season. Jennifer Lopez, who was brought in as a judge
in season ten, called it a beautiful song-moment that she will never forget. Jason Castro's semi-final performance of "Hallelujah" also received considerable
attention, and it propelled Jeff Buckley's version of the song to the top of the Billboard digital song chart. This was the first season in which contestants'
recordings were released onto iTunes after their performances, and although sales information was not released so as not to prejudice the contest, leaked
information indicated that contestants' songs frequently reached the top of iTunes sales charts.
</item 17>

<item 18>
Beyoncé
The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance for
"Dangerously in Love 2", Best R&B Song and Best Rap/Sung Collaboration for "Crazy in Love", and Best R&B Performance by a Duo or Group with Vocals for "The
Closer I Get to You" with Luther Vandross.
</item 18>

<item 19>
KMJQ
KMJQ, (Majic 102.1), is an Urban Adult Contemporary-formatted radio station located in Houston, Texas. Owned by Radio One, it is one of the most well-programmed
heritage urban contemporary stations in the U.S. and has a strong listenership repertoire among listeners in Houston. Co-owned with KBXX and KROI, its studios
are located in the Greenway Plaza district, and its 100 kW transmitter is based outside Missouri City, Texas. It is one of the high-ranking stations in Greater
Houston, commanding a Top 5 position according to Arbitron, with KMJQ sometimes reaching number-one on many reports.
</item 19>

<item 20>
CKCW-FM
CKCW-FM is a Canadian radio station broadcasting at 94.5 FM in Moncton, New Brunswick. The station plays a hot adult contemporary format branded as "K94.5" and
is owned by the Maritime Broadcasting System.
</item 20>

<item 21>
Crystal (Ahmad Jamal album)
Crystal is an album by American jazz pianist Ahmad Jamal featuring performances recorded in 1987 and released on the Atlantic label.
</item 21>

<item 22>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 22>

<item 23>
All That Echoes
All That Echoes is the sixth studio album by American singer-songwriter Josh Groban, produced by Rob Cavallo. The album debuted at number one on the "Billboard"
200, selling 145,000 copies in its first week. The album has sold 532,000 copies in the United States as of April 2015.
</item 23>

<item 24>
Adult contemporary music
Artists contributing to this format include mainly soft rock/pop singers such as, Andy Williams, Johnny Mathis, Nana Mouskouri, Celine Dion, Julio Iglesias,
Frank Sinatra, Barry Manilow, Engelbert Humperdinck, and Marc Anthony.
</item 24>

<item 25>
Cool It Now
With the group now signed to MCA Records, "Cool It Now" (and the album from which it came) was given more extensive and widespread promotion than any single
from their previous album (which had been released through a smaller, independent label), and helped bring the group a bigger fan base. The song was the group's
first top 10 pop single, peaking at number four on the pop chart, and their second number one R&B hit.
</item 25>

<item 26>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 26>

<item 27>
Candy Coburn
Candy Coburn is an American national performing country music artist who has shared the stage with many notable artists, including Brooks and Dunn, Kellie
Pickler, Montgomery Gentry, Blake Shelton, Miranda Lambert, Gary Allan, Josh Turner, Lady Antebellum and others. Scheduled to release her third album in 2010,
Candy's most notable contribution to music so far has been her song, "Pink Warrior."
</item 27>

<item 28>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 28>

<item 29>
Adult contemporary music
Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and
the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned
WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as
Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground
listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully
monetize the format and provide the foundation for financial success enjoyed to this day
</item 29>

<item 30>
Aaron Spelling
Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels
(1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed
(1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
</item 30>

<item 31>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 31>

<item 32>
Johnny Dare
Johnny Dare (born John William Caprefoli) is an American radio personality. He is host of "The Johnny Dare Morning Show" the morning show for 98.9 The Rock in
Kansas City, Missouri. He is one of the station's more prominent figures, and hosts the station's annual concert festival, Rockfest, which has grown to become
the biggest one-day concert event in the country.
</item 32>

<item 33>
American Idol
A special tribute to Simon Cowell was presented in the finale for his final season with the show. Many figures from the show's past, including Paula Abdul, made
an appearance.
</item 33>

<item 34>
If There Was a Way
If There Was a Way is the fourth album by Dwight Yoakam. Five of its tracks would rise into the Top 40 of the Billboard Hot Country Singles chart in 1991 and
1992. They were "Turn It On, Turn It Up, Turn Me Loose" at No. 11, "You're the One" at No. 5, "Nothing's Changed Here" at No. 15, "It Only Hurts When I Cry" at
No. 7 "Send a Message to My Heart", (a duet with fellow Pikeville, Kentucky native Patty Loveless) at No. 47, and finally the No. 18 "The Heart That You Own".
"Takes a Lot to Rock You" was also made into a music video. The album rose to No. 7 on the Country Albums chart.
</item 34>

<item 35>
WYYU
WYYU FM 104.5 ("Mixx 104-5", pronounced "mix one oh four five") is a radio station broadcasting an adult contemporary music format, and licensed to serve
Dalton, Georgia, United States. The station is owned by North Georgia Radio Group, L.P. and features programming from CBS Radio and Westwood One.
</item 35>

<item 36>
Select Records
Select Records is an American record label. Among its most popular acts were the Real Roxanne, Chubb Rock, AMG, The Jerky Boys, Kid 'n Play, UTFO, Whistle, and
Gary Private. From 1990 to 1995, it had a distribution deal with Elektra Records and is still distributed by the Warner Music Group's Alternative Distribution
Alliance. It also had a dance-music sub-label called Active Records.
</item 36>

<item 37>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 37>

<item 38>
Night Rocker
Night Rocker is the debut studio album by the American actor David Hasselhoff. It was released in January 1985 on Silver Blue Records, produced by record
producer Joel Diamond.
</item 38>

<item 39>
Randi Mayem Singer
Randi Mayem Singer earned her undergraduate degree in political science at the University of California, Berkeley, before pursuing a career in broadcast
journalism. Before selling her first script, Singer worked as a news reporter for KMEL San Francisco and as a news anchor for LA radio stations KRLA, KRTH and
KFI, using the pseudonym Randi Allison.
</item 39>

<item 40>
Adult contemporary music
A notable pattern that developed during the 2000s and 2010s has been for certain pop songs to have lengthy runs on AC charts, even after the songs have fallen
off the Hot 100. Adrian Moreira, senior vice president for adult music for RCA Music Group, said, "We've seen a fairly tidal shift in what AC will play". Rather
than emphasizing older songs, adult contemporary was playing many of the same songs as top 40 and adult top 40, but only after the hits had become established.
An article on MTV's website by Corey Moss describes this trend: "In other words, AC stations are where pop songs go to die a very long death. Or, to optimists,
to get a second life."
</item 40>

<item 41>
Steven Adler
Steven Adler (born Michael Coletti; January 22, 1965) is an American musician. He is best known as the former drummer and co-songwriter of the hard rock band
Guns N' Roses, with whom he achieved worldwide success in the late 1980s. Adler was fired from Guns N' Roses over his heroin addiction in 1990, following which
he reformed his old band Road Crew and briefly joined BulletBoys, which both proved unsuccessful. During the 2000s, Adler was the drummer of the band Adler's
Appetite, and from 2012, he had held the same position in the band Adler. In early 2017, he declared that he has no intention to continue with the band and that
the band has now dissolved, with the reason being his lack of interest in performing during poorly attended concerts. He appeared on the second and fifth
seasons of the reality TV show "Celebrity Rehab with Dr. Drew", as well as on the first season of its spin-off "Sober House". He was inducted into the Rock and
Roll Hall of Fame in 2012 as a member of Guns N' Roses.
</item 41>

<item 42>
How Am I Supposed to Live Without You
``How Am I Supposed to Live Without You ''was supposed to be recorded by the duo Air Supply. But when Arista President Clive Davis asked for permission to
change the lyrics of the chorus, Bolton refused, and Davis let go of the song. Subsequently Laura Branigan recorded it as written, and it became the first major
hit for the two songwriters. Bolton's own rendition became a worldwide hit in early 1990.
</item 42>

<item 43>
Focus (Chico Freeman album)
Focus is an album by American jazz saxophonist Chico Freeman featuring Arthur Blythe recorded in 1994 and released on the Contemporary label.
</item 43>

<item 44>
Arctic Moon
Arctic Moon later became synonymous with labels such as Armada Music and Aly & Fila’s Future Sound of Egypt Recordings internet radio show. He released singles
"True Romance" and "Adelaide" on the latter label. The tracks peaked on download charts and gained large support from other DJs.
</item 44>

<item 45>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 45>

<item 46>
Tom Flannery
Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of
the most gifted songwriters to emerge at the turn of the century."
</item 46>

<item 47>
Terry Nelson (musician)
Terry Nelson Skinner (born August 24, 1947) was an American disc jockey from Russellville, Alabama, United States. Together with a group of studio musicians,
Nelson released a single in 1971 under the name C. Company featuring Terry Nelson. The single, entitled "Battle Hymn of Lt. Calley", was a spoken-word recording
with a musical background which defended William Calley and the incident at My Lai, for which Calley was court-martialed in 1970-71. Originally issued on a
small local label, Quickit Records, it was reissued nationally on Plantation Records in April 1971. The single reached No. 37 on the "Billboard" Hot 100 charts
and No. 49 on Hot Country Songs.
</item 47>

<item 48>
Back of My Mind
Back of My Mind is the fourth studio album by singer Christopher Cross, released in 1988 through Warner Bros. Records. After both the album and its singles
failed to chart in the United States (although "I Will (Take You Forever)" did chart in several other countries) and due in large part to the general decline in
sales beginning with "Another Page" (1983), Cross was soon released from Warner Bros. "Swept Away" was previously heard on a few episodes of the TV show
"Growing Pains" in 1987. It would be nearly five years until Cross signed a new recording contract with BMG and release a new album, "Rendezvous", in 1993.
</item 48>

<item 49>
WAJI
WAJI (95.1 FM) is a radio station broadcasting an adult contemporary format. Licensed to Fort Wayne, Indiana, United States, the station is currently owned by
Sarkes Tarzian, Inc.
</item 49>

<item 50>
Adult contemporary music
Another format, rhythmic AC, in addition to playing all the popular hot and soft AC music, past and present, places a heavy emphasis on disco as well as 1980s
and 1990s dance hits, such as those by Amber, C&C Music Factory and Black Box, and includes dance remixes of pop songs, such as the Soul Solution mix of Toni
Braxton's "Unbreak My Heart".
</item 50>

<item 51>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 51>

<item 52>
CKNR-FM
CKNR-FM is a Canadian radio station, which broadcasts an adult contemporary format at 94.1 MHz in Elliot Lake, Ontario. The station uses the on-air brand "Moose
FM".
</item 52>

<item 53>
CKSY-FM
CKSY-FM is a radio station located in Chatham-Kent, Ontario. Owned by Blackburn Radio, the station broadcasts an adult contemporary format on 94.3 FM. CKSY is
co-owned with adult-hits station CKUE-FM and country-formatted CFCO-AM-FM.
</item 53>

<item 54>
Jazz Contemporary
Jazz Contemporary is an album by American jazz trumpeter Kenny Dorham featuring performances recorded in 1960 and released on the Time label. The album features
the recording debut of pianist Steve Kuhn.
</item 54>

<item 55>
Madonna (entertainer)
Madonna's emergence occurred during the advent of MTV; Chris Nelson from The New York Times spoke of pop artists like Madonna saying, "MTV, with its almost
exclusively lip-synched videos, ushered in an era in which average music fans might happily spend hours a day, every day, watching singers just mouth the
words." The symbiotic relationship between the music video and lip-syncing led to a desire for the spectacle and imagery of the music video to be transferred to
live stage shows. He added, "Artists like Madonna and Janet Jackson set new standards for showmanship, with concerts that included not only elaborate costumes
and precision-timed pyrotechnics but also highly athletic dancing. These effects came at the expense of live singing." Thor Christensen of The Dallas Morning
News commented that while Madonna earned a reputation for lip-syncing during her 1990 Blond Ambition World Tour, she has subsequently reorganized her
performances by "stay[ing] mostly still during her toughest singing parts and [leaves] the dance routines to her backup troupe ... [r]ather than try to croon
and dance up a storm at the same time."
</item 55>

<item 56>
WMEZ
WMEZ is a soft rock radio station in the Pensacola, Florida, market owned by Cumulus Media Inc. through licensee Cumulus Licensing LLC. It broadcasts an adult
contemporary format using the name "Today's Soft Rock 94.1" on FM frequency 94.1 MHz. Its studios are in Pensacola and its transmitter is near Robertsdale,
Alabama.
</item 56>

<item 57>
Change of Heart (Eric Carmen album)
Change of Heart is a 1978 album by Eric Carmen. It was his third solo LP, and reached #137 on the "Billboard" album chart.
</item 57>

<item 58>
June Rochelle
June Rochelle is an American contemporary gospel singer, songwriter, executive media producer, editor, and talent scout from Indianapolis, Indiana. Her music
infuses gospel, soul, pop, r&b, and jazz. Her debut album, "Changing Places", garnered a Grammy ballot. Her next albums are "Play This", and "June Rochelle
Christmas" ' Rochelle is the first African-American to headline ABC's-RTV6 Circle of Lights. She was previously a backing vocalist for Diana Ross and Celine
Dion. June Rochelle is also the founder of "Good Deeds People" a "public-benefit" charity and June Rochelle Media.
</item 58>

<item 59>
David Kristian
David Kristian has been involved in audio for media since the early 1980s, when he first started work as an animation and experimental filmmaker at a
New-Brunswick, Canada TV station. Upon relocating to Montreal, Kristian decided to abandon film-making in order to focus on a music career, first as a solo
artist, then as the keyboardist and synthesist for the group Psyche, with whom he recorded "The Influence" in Germany.
</item 59>

<item 60>
19 Somethin'
"19 Somethin'" is a song written by David Lee and Chris DuBois, and recorded by American country music singer Mark Wills. It was released in September 2002 as
the first single from his "Greatest Hits" album. The song spent six weeks at number one on the Hot Country Songs chart in early 2003. It also reached number 23
on the "Billboard" Hot 100 chart and was the longest-lasting of Wills's Number One hits. The song would go on to become the number two country song of the
Decade on Billboard's Hot Country Songs Chart.
</item 60>

<item 61>
Closer (Josh Groban album)
Closer is the second studio album by vocalist Josh Groban, released in November 2003. Much like his first studio album, half of this album's songs are sung in
English, with the remainder sung in various other languages (Italian, Spanish and French). "Closer" was the top selling classical album of the 2000s in the US,
according to Nielsen SoundScan.
</item 61>

<item 62>
I Think I Love You
``I Think I Love You ''is a song composed by songwriter Tony Romeo in 1970. It was released as the debut single by The Partridge Family pop group, featuring
David Cassidy on lead vocals and Shirley Jones on background vocals. The Partridge Family version was a number - one hit on the Billboard Hot 100 in November
1970. The alternative rock band Voice of the Beehive scored a hit cover version of their own in 1991. There have also been many other cover versions of this
song, most notably, Perry Como, Kaci, Katie Cassidy, Paul Westerberg, Constantine Maroulis, and the new In Search of the Partridge Family cast on VH1.
</item 62>

<item 63>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 63>

<item 64>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 64>

<item 65>
Addicted (Ace Young song)
"Addicted" is Ace Young's second single, after his 2006 song "Scattered". "Addicted" is the first and only single from his self-titled 2008 CD. The song was
written by Desmond Child and Andreas Carlsson, who was part of the team who wrote for the Backstreet Boys. It was produced by Desmond Child.
</item 65>

<item 66>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 66>

<item 67>
John Mayer
Around this time Mayer announced that he was "closing up shop on acoustic sensitivity".  In the spring of 2005, Mayer formed the John Mayer Trio with bassist
Pino Palladino and drummer Steve Jordan, both of whom he had met through studio sessions. The trio combined blues and rock music. In October 2005 they opened
for the Rolling Stones and that November released a live album called Try! The band took a break in mid-2006.
</item 67>

<item 68>
Adult contemporary music
One big impetus for the development of the AC radio format was that, when rock and roll music first became popular in the mid-1950s, many more conservative
radio stations wanted to continue to play current hit songs while shying away from rock. These middle of the road (or "MOR") stations also frequently included
older, pre-rock-era adult standards and big band titles to further appeal to adult listeners who had grown up with those songs.
</item 68>

<item 69>
WKRP in Cincinnati
The opening theme, a soft rock / pop number called ``WKRP In Cincinnati Main Theme, ''was composed by Tom Wells, with lyrics by series creator Hugh Wilson, and
was performed by Steve Carlisle. An urban legend circulated at the time that Richard Sanders (who had comparable vocal characteristics to Carlisle) had recorded
the song. Wilson stated in the commentary for the first season's DVD set that this was simply not true. (Sanders would later`` sing'' the lyrics in a promo spot
on VH1 for The New WKRP in Cincinnati, which parodied the U2 song, ``Numb. '')
</item 69>

<item 70>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 70>

<item 71>
Breakwater Cat
Breakwater Cat is the tenth album by American singer Thelma Houston, released in 1980 on RCA Records. The 12" single "Suspicious Minds" became a popular club
hit. "Breakwater Cat" contains five songs written by Jimmy Webb, who was also the executive producer of the album.
</item 71>

<item 72>
Barbara Pittman
Barbara Pittman (April 6, 1938 – October 29, 2005) was an American singer, one of the few female singers to record at Sun Studio. As a young teenager, she
recorded some demos of songs for others. Pittman's most popular recordings include "I Need A Man" on the Sun label and "Two Young Fools In Love", released on
Sam Phillips' International label.
</item 72>

<item 73>
WXKC
WXKC (99.9 FM, "Classy 100") is a radio station in Erie, Pennsylvania. It plays adult contemporary music and is owned by Cumulus Media.
</item 73>

<item 74>
Turn Me On (Mark Dinning song)
``Turn Me On ''Single by Norah Jones from the album First Sessions / Come Away with Me Released 2003 Format CD single Recorded 2002 Genre Jazz, pop Length 2: 34
Label Blue Note Songwriter (s) John D. Loudermilk Producer (s) Lee Alexander, Norah Jones Norah Jones singles chronology`` Come Away with Me'' (2003) ``Turn Me
On ''(2003)`` Sunrise'' (2004) ``Come Away with Me ''(2003)`` Turn Me On'' (2004) ``Sunrise ''(2004)
</item 74>

<item 75>
When I Could Come Home to You
"When I Could Come Home to You" is a song co-written and recorded by American country music artist Steve Wariner. It was released in October 1989 as the third
single from the album "I Got Dreams". The song reached #5 on the "Billboard" Hot Country Singles chart. Wariner wrote the song with Roger Murrah.
</item 75>

<item 76>
Crystal Kay
After releasing her debut single "Eternal Memories" (1999) Crystal Kay gained fame for her third studio album, "Almost Seventeen" (2002), which debuted at
number 2 on the Japanese Oricon charts. "Almost Seventeen" eventually sold over 400,000 copies and was certified platinum by the Recording Industry Association
of Japan. Crystal Kay, formerly signed to Epic Records, a sub-label of Sony Music Japan for 12 years, suddenly transferred to Delicious Deli Records, a
sub-label of Universal Music Japan in 2011.
</item 76>

<item 77>
Airplay (band)
Airplay was a short-lived American band, formed by David Foster and Jay Graydon. The band released a self-titled album in 1980, containing "Nothin' You Can Do
About It" (originally recorded by The Manhattan Transfer) and a cover of the Earth, Wind & Fire hit "After the Love Has Gone", written by Foster and Graydon
with Bill Champlin.
</item 77>

<item 78>
WRNJ
WRNJ (1510 AM) is a radio station in Hackettstown, New Jersey broadcasting an adult contemporary format. The station is owned locally by WRNJ Radio, Inc. and
features programing from ABC News Radio.
</item 78>

<item 79>
American Idol
American Idol has traditionally released studio recordings of contestants' performances as well as the winner's coronation single for sale. For the first five
seasons, the recordings were released as a compilation album at the end of the season. All five of these albums reached the top ten in Billboard 200 which made
then American Idol the most successful soundtrack franchise of any motion picture or television program. Starting late in season five, individual performances
were released during the season as digital downloads, initially from the American Idol official website only. In season seven the live performances and studio
recordings were made available during the season from iTunes when it joined as a sponsor. In Season ten the weekly studio recordings were also released as
compilation digital album straight after performance night.
</item 79>

<item 80>
CJCW
CJCW is a Canadian radio station broadcasting at 590 AM in Sussex, New Brunswick. The station plays an adult contemporary format and is owned & operated by the
Maritime Broadcasting System. The station has been on the air since June 1975.
</item 80>

<item 81>
Adult contemporary music
AC radio stations may play mainstream music, but they will exclude hip hop, dance tracks, hard rock, and some forms of teen pop, as they are less popular
amongst the target demographic of these radio stations, which is intended for an adult audience. AC radio often targets the 25–44 age group, the demographic
that has received the most attention from advertisers since the 1960s. A common practice in recent years is that many adult contemporary stations play less
newer music because they also give ample airtime to hits of the past, so the de-emphasis on new songs slows the progression of the AC chart.
</item 81>

<item 82>
CJRL-FM
CJRL-FM is a Canadian radio station, broadcasting at 89.5 FM in Kenora, Ontario. The station broadcasts an adult contemporary format branded as 89.5 The Lake.
</item 82>

<item 83>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 83>

<item 84>
Oedipus (DJ)
Oedipus (real name Edward Hyson) is an American radio personality. Oedipus’s radio career began in 1975 as a D.J. at the Massachusetts Institute of Technology’s
college station WTBS (today WMBR). He gained notoriety by starting the first Punk rock radio show in America, introducing Punk and New Wave to Boston and to the
country.
</item 84>

<item 85>
Light Sings
"Light Sings" is a song written by Will Holt and Gary William Friedman and performed by The 5th Dimension. It reached #12 on the U.S. adult contemporary chart,
#15 on the Canadian adult contemporary chart, #22 on the Canadian pop chart, and #44 on the "Billboard" Hot 100 in 1971. It was featured on their 1971 album,
"Love's Lines, Angles and Rhymes".
</item 85>

<item 86>
Madonna (entertainer)
To allow for greater movement while dancing and singing, Madonna was one of the earliest adopters of hands-free radio-frequency headset microphones, with the
headset fastened over the ears or the top of the head, and the microphone capsule on a boom arm that extended to the mouth. Because of her prominent usage, the
microphone design came to be known as the "Madonna mic". Metz noted that Madonna represents a paradox as she is often perceived as living her whole life as a
performance. While her big-screen performances are panned, her live performances are critical successes. Madonna was the first artist to have her concert tours
as reenactment of her music videos. Author Elin Diamond explained that reciprocally, the fact that images from Madonna's videos can be recreated in a live
setting enhances the realism of the original videos. Thus her live performances have become the means by which mediatized representations are naturalized.
Taraborrelli said that encompassing multimedia, latest technology and sound systems, Madonna's concerts and live performances are deemed as "extravagant show
piece, a walking art show."
</item 86>

<item 87>
Lovin' All Night
"Lovin' All Night" is a song written and performed by American country music artist Rodney Crowell. It was released in March 1992 as the first single from his
album "Life Is Messy". The song peaked at number 10 on the Billboard Hot Country Singles and Tracks chart.
</item 87>

<item 88>
Larry Norman
Larry David Norman (April 8, 1947 – February 24, 2008) was an American musician, singer, songwriter, record label owner, and record producer. He is considered
to be one of the pioneers of Christian rock music, and released more than 100 albums.
</item 88>

<item 89>
CMT Cross Country
CMT Cross Country is a television show broadcast on Country Music Television and Palladia that pairs two country music artists together. Each episode of CMT
Cross Country features a different set of stars playing together. It is similar in format to "CMT Crossroads", except that in this series, both of the two
artists are predominantly known for their country music contributions, as opposed to "Crossroads", where one of the two artists is from outside the traditional
country genre.
</item 89>

<item 90>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 90>

<item 91>
Adult contemporary music
In its early years of existence, the smooth jazz format was considered to be a form of AC, although it was mainly instrumental, and related a stronger
resemblance to the soft AC-styled music. For many years, artists like George Benson, Kenny G and Dave Koz had crossover hits that were played on both smooth
jazz and soft AC stations.
</item 91>

<item 92>
Just Got Started Lovin' You
"Just Got Started Lovin' You" is a song co-written and recorded by American country music artist James Otto. It was released in July 2007 as the first single
from his album "Sunset Man". On the Hot Country Songs chart dated for May 17, 2008, the song has also become Otto's first (and to date, his only) number-one
hit. The song was also the number one song on Billboard's year-end 2008 Hot Country Songs chart.
</item 92>

<item 93>
'Til I Gain Control Again
``'Til I Gain Control Again ''is a country song written by Rodney Crowell and originally recorded by Emmylou Harris in 1975. The song was included on her 1975
studio album Elite Hotel and was performed by Alison Krauss in 2016 as part of a tribute album to Harris titled: The Life & Songs of Emmylou Harris. The song
was covered by Willie Nelson on his`` Greatest Hits (& Some That Will Be)'', a compilation album by country artist Willie Nelson released in 1981 as a double -
LP. The song was later covered by Crystal Gayle in 1982 and Blue Rodeo in 1993. Crowell recorded his own version of the song on his 1981 self - titled album. It
was also covered by Van Morrison on his Pay the Devil Album out in 2006. The gothic band This Mortal Coil covered this song on their album Blood released on
April 22, 1991.
</item 93>

<item 94>
Arturo Tappin
Arturo Tappin is a smooth jazz and jazz/reggae saxophonist from Barbados. He has performed with Roberta Flack, Monty Alexander, and on an album by Luther
Vandross.
</item 94>

<item 95>
Love Hurts
The song was introduced in December 1960 as an album track on A Date with The Everly Brothers, but was never released as a single (A-side or B - side) by the
Everlys. The first hit version of the song was by Roy Orbison, who earned Australian radio play, hitting the Top Five of that country's singles charts in 1961.
A recording by Emmylou Harris and Gram Parsons was included on Parsons' posthumously released Grievous Angel album. After Parsons' 1973 death, Harris made the
song a staple of her repertoire, and has included it in her concert set lists from the 1970s to the present. Harris has since re-recorded the song twice.
</item 95>

<item 96>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 96>

<item 97>
Aretha Franklin
After turning 18, Franklin confided to her father that she aspired to follow Sam Cooke to record pop music. Serving as her manager, C.L. agreed to the move and
helped to produce a two - song demo that soon was brought to the attention of Columbia Records, who agreed to sign her in 1960. Franklin was signed as a ``five
- percent artist ''. During this period, Franklin would be coached by choreographer Cholly Atkins to prepare for her pop performances. Before signing with
Columbia, Sam Cooke tried to persuade Franklin's father to have his label, RCA sign Franklin. He had also been courted by local record label owner Berry Gordy
to sign Franklin and her elder sister Erma to his Tamla label. Franklin's father felt the label was not established enough yet. Franklin's first Columbia
single,`` Today I Sing the Blues'', was issued in September 1960 and later reached the top ten of the Hot Rhythm & Blues Sellers chart.
</item 97>

<item 98>
You Were on My Mind
``You Were on My Mind ''is a popular song written by Sylvia Fricker in 1962 in a bathtub in a suite at the Hotel Earle in Greenwich Village. She wrote it in the
bathroom because`` it was the only place... the cockroaches would not go''. It was originally performed by Fricker and her then husband - to - be Ian Tyson as
the duo Ian & Sylvia and they recorded it for their 1964 album, Northern Journey. It was published in sheet form by M. Witmark & Sons of New York City in 1965.
In 1965 the song was covered in an up - tempo version, with slightly altered lyrics and melody by the California pop quintet We Five. Their recording reached #
3 on the Billboard Hot 100 chart in September 1965 and topped the Billboard easy listening chart for five weeks. Billboard ranked the record as the No. 4 song
of 1965. The performance by We Five is noteworthy for the gradual buildup in intensity, starting off somewhat flowing and gentle, increasing in intensity in the
third stanza and remaining so through the fourth stanza. The fifth and final stanza starts off gently and concludes very intensely, ending with a series of
guitar chords.
</item 98>

<item 99>
Crook & Chase
Crook & Chase is an American television talk show hosted by Lorianne Crook and Charlie Chase, focusing primarily but not exclusively on country music.
</item 99>

<item 100>
1100 Bel Air Place
1100 Bel Air Place is an album of love songs performed by Julio Iglesias, and released by Columbia Records in 1984. It was the first of Iglesias' albums to be
performed largely in English, and it is generally considered his breakthrough album in English speaking markets.
</item 100>
=== END ITEM id=12f30120a16984c3 ===
