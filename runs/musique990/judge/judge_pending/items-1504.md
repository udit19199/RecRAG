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

This file has 6 items.

=== ITEM id=88ddedeb235f8077 ===
Gold sentences and facts:
Sentence 0: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 0.0: Israel, officially the State of Israel, is a sovereign state in Western Asia.
  Fact 0.1: Israel's Hebrew name is יִשְׂרָאֵל (Yisrā'el) and its Arabic name is إِسْرَائِيل (Isrāʼīl).
  Fact 0.2: The official Hebrew name of Israel is מְדִינַת יִשְׂרָאֵל (Medīnat Yisrā'el).
  Fact 0.3: The official Arabic name of Israel is دولة إِسْرَائِيل (Dawlat Isrāʼīl).
  Fact 0.4: Israel is situated in the Middle East.
  Fact 0.5: Israel is situated at the southeastern shore of the Mediterranean Sea.
  Fact 0.6: Israel is situated at the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 0.7: Israel shares land borders with Lebanon to the north.
  Fact 0.8: Israel shares land borders with Syria to the northeast.
  Fact 0.9: Israel shares land borders with Jordan to the east.
  Fact 0.10: Israel shares land borders with the Palestinian territories to the east and west.
  Fact 0.11: The Palestinian territories comprise the West Bank and the Gaza Strip.
  Fact 0.12: The Palestinian territories are claimed by the State of Palestine.
  Fact 0.13: The Palestinian territories are partially controlled by Israel.
  Fact 0.14: Israel shares a land border with Egypt to the southwest.
  Fact 0.15: Israel contains geographically diverse features within its relatively small area.
  Fact 0.16: Israel's financial and technology center is Tel Aviv.
  Fact 0.17: Jerusalem is Israel's self-designated capital.
  Fact 0.18: Jerusalem is the most populous individual city under the country's governmental administration.
  Fact 0.19: Israeli sovereignty over Jerusalem is internationally unrecognized.
Sentence 1: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 1.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 1.1: The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia.
  Fact 1.2: From the mid-18th century, the Al Saud, imbued with the religious zeal of the Wahhabi Islamic movement, became aggressively expansionist.
  Fact 1.3: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 1.4: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 1.5: Those wars resulted in Abdulaziz establishing the Kingdom of Saudi Arabia in 1930.
Sentence 2: In 1963 Flexer moved to Canada settling in Winnipeg, Manitoba where he became involved in the anti-war movement protesting the Vietnam War and participated in the celebrated removal of Dow Chemical from the U of M campus. In 1968 he moved to Montreal. Following a brief stay in Israel in 1970, where he lived and worked on kibbutz Gan-Shmuel, he moved back to Canada and settled in Toronto in 1970. There he joined the Waffle, a radical socialist tendency within the New Democratic Party, becoming its provincial organizer in Ontario. Moving leftward, he helped form the Red Circle, a Marxist tendency within the Waffle. When the Waffle was forced out of the NDP in 1972, Flexer and the Red Circle split with the Waffle, opposing its decision to leave the NDP, and tried to continue Marxist activities within the NDP.
  Fact 2.0: In 1963 Flexer moved to Canada, settling in Winnipeg, Manitoba.
  Fact 2.1: Flexer became involved in the anti-war movement protesting the Vietnam War in Winnipeg.
  Fact 2.2: Flexer participated in the celebrated removal of Dow Chemical from the U of M campus.
  Fact 2.3: In 1968 Flexer moved to Montreal.
  Fact 2.4: Following a brief stay in Israel in 1970, Flexer lived and worked on kibbutz Gan-Shmuel.
  Fact 2.5: Flexer moved back to Canada in 1970 and settled in Toronto.
  Fact 2.6: In Toronto, Flexer joined the Waffle, a radical socialist tendency within the New Democratic Party.
  Fact 2.7: Flexer became the Waffle's provincial organizer in Ontario.
  Fact 2.8: Flexer helped form the Red Circle, a Marxist tendency within the Waffle.
  Fact 2.9: When the Waffle was forced out of the NDP in 1972, Flexer and the Red Circle split with the Waffle.
  Fact 2.10: Flexer and the Red Circle opposed the Waffle's decision to leave the NDP.
  Fact 2.11: Flexer and the Red Circle tried to continue Marxist activities within the NDP.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea, north of Yemen.
  Fact 3.3: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal.
  Fact 3.4: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 3.5: Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.6: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.7: Because the boundaries are undefined, the exact size of Saudi Arabia remains unknown.
  Fact 3.8: The Saudi government estimate of the country's size is 2,217,949 square kilometres.
  Fact 3.9: Other reputable estimates of the country's size vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 3.10: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 3.11: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas.
  Fact 3.12: In the early 1990s, population distribution varied greatly among the densely populated interior oases.
  Fact 3.13: In the early 1990s, population distribution varied greatly among the vast, almost empty deserts.

Retrieved items:
<item 1>
Military history of the United States
The Persian Gulf War was a conflict between Iraq and a coalition force of 34 nations led by the United States. The lead up to the war began with the Iraqi
invasion of Kuwait in August 1990 which was met with immediate economic sanctions by the United Nations against Iraq. The coalition commenced hostilities in
January 1991, resulting in a decisive victory for the U.S. led coalition forces, which drove Iraqi forces out of Kuwait with minimal coalition deaths. Despite
the low death toll, over 180,000 US veterans would later be classified as "permanently disabled" according to the US Department of Veterans Affairs (see Gulf
War Syndrome). The main battles were aerial and ground combat within Iraq, Kuwait and bordering areas of Saudi Arabia. Land combat did not expand outside of the
immediate Iraq/Kuwait/Saudi border region, although the coalition bombed cities and strategic targets across Iraq, and Iraq fired missiles on Israeli and Saudi
cities.
</item 1>

<item 2>
Umayyad Caliphate
Around 746, Abu Muslim assumed leadership of the Hashimiyya in Khurasan. In 747, he successfully initiated an open revolt against Umayyad rule, which was
carried out under the sign of the black flag. He soon established control of Khurasan, expelling its Umayyad governor, Nasr ibn Sayyar, and dispatched an army
westwards. Kufa fell to the Hashimiyya in 749, the last Umayyad stronghold in Iraq, Wasit, was placed under siege, and in November of the same year Abu al-Abbas
was recognized as the new caliph in the mosque at Kufa.[citation needed] At this point Marwan mobilized his troops from Harran and advanced toward Iraq. In
January 750 the two forces met in the Battle of the Zab, and the Umayyads were defeated. Damascus fell to the Abbasids in April, and in August, Marwan was
killed in Egypt.
</item 2>

<item 3>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 3>

<item 4>
Iran
Iran has an area of 1,648,195 km2 (636,372 sq mi). Iran lies between latitudes 24° and 40° N, and longitudes 44° and 64° E. Its borders are with Azerbaijan (611
km or 380 mi, with Azerbaijan-Naxcivan exclave, 179 km or 111 mi) and Armenia (35 km or 22 mi) to the north-west; the Caspian Sea to the north; Turkmenistan
(992 km or 616 mi) to the north-east; Pakistan (909 km or 565 mi) and Afghanistan (936 km or 582 mi) to the east; Turkey (499 km or 310 mi) and Iraq (1,458 km
or 906 mi) to the west; and finally the waters of the Persian Gulf and the Gulf of Oman to the south.
</item 4>

<item 5>
Gulf War
The Gulf War (2 August 1990 -- 28 February 1991), codenamed Operation Desert Shield (2 August 1990 -- 17 January 1991) for operations leading to the buildup of
troops and defence of Saudi Arabia and Operation Desert Storm (17 January 1991 -- 28 February 1991) in its combat phase, was a war waged by coalition forces
from 35 nations led by the United States against Iraq in response to Iraq's invasion and annexation of Kuwait.
</item 5>

<item 6>
Iran
Comprising a land area of 1,648,195 km2 (636,372 sq mi), it is the second-largest country in the Middle East and the 18th-largest in the world. With 78.4
million inhabitants, Iran is the world's 17th-most-populous country. It is the only country that has both a Caspian Sea and an Indian Ocean coastline. Iran has
long been of geostrategic importance because of its central location in Eurasia and Western Asia, and its proximity to the Strait of Hormuz.
</item 6>

<item 7>
Geology
Some modern scholars, such as Fielding H. Garrison, are of the opinion that the origin of the science of geology can be traced to Persia after the Muslim
conquests had come to an end. Abu al-Rayhan al-Biruni (973–1048 CE) was one of the earliest Persian geologists, whose works included the earliest writings on
the geology of India, hypothesizing that the Indian subcontinent was once a sea. Drawing from Greek and Indian scientific literature that were not destroyed by
the Muslim conquests, the Persian scholar Ibn Sina (Avicenna, 981–1037) proposed detailed explanations for the formation of mountains, the origin of
earthquakes, and other topics central to modern geology, which provided an essential foundation for the later development of the science. In China, the polymath
Shen Kuo (1031–1095) formulated a hypothesis for the process of land formation: based on his observation of fossil animal shells in a geological stratum in a
mountain hundreds of miles from the ocean, he inferred that the land was formed by erosion of the mountains and by deposition of silt.
</item 7>

<item 8>
Umayyad Caliphate
From the caliphate's north-western African bases, a series of raids on coastal areas of the Visigothic Kingdom paved the way to the permanent occupation of most
of Iberia by the Umayyads (starting in 711), and on into south-eastern Gaul (last stronghold at Narbonne in 759). Hisham's reign witnessed the end of expansion
in the west, following the defeat of the Arab army by the Franks at the Battle of Tours in 732. In 739 a major Berber Revolt broke out in North Africa, which
was subdued only with difficulty, but it was followed by the collapse of Umayyad authority in al-Andalus. In India the Arab armies were defeated by the south
Indian Chalukya dynasty and by the north Indian Pratiharas Dynasty in the 8th century and the Arabs were driven out of India. In the Caucasus, the confrontation
with the Khazars peaked under Hisham: the Arabs established Derbent as a major military base and launched several invasions of the northern Caucasus, but failed
to subdue the nomadic Khazars.
</item 8>

<item 9>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 9>

<item 10>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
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
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 12>

<item 13>
Operation Praying Mantis
According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict
between the Persian Gulf neighbors.
</item 13>

<item 14>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 14>

<item 15>
Ur
Ur (Sumerian: Urim; Sumerian Cuneiform: 𒋀𒀕𒆠 URIM or 𒋀𒀊𒆠 URIM; Akkadian: Uru; Arabic: أور ‎ ‎) was an important Sumerian city - state in ancient Mesopotamia,
located at the site of modern Tell el - Muqayyar (Arabic: تل المقير ‎ ‎) in south Iraq's Dhi Qar Governorate. Although Ur was once a coastal city near the mouth
of the Euphrates on the Persian Gulf, the coastline has shifted and the city is now well inland, on the south bank of the Euphrates, 16 kilometres (9.9 mi) from
Nasiriyah in modern - day Iraq.
</item 15>

<item 16>
Xorazm Region
Xorazm Region (Uzbek: Xorazm viloyati, Хоразм вилояти, خارەزم ۋىلايەتى) or Khorezm Region as it is still more commonly known, is a viloyat (region) of
Uzbekistan located in the northwest of the country in the lower reaches of the Amu-Darya River. It borders with Turkmenistan, Karakalpakstan, and Bukhara
Region. It covers an area of 6,464 square kilometres (2,496 sq mi). The population is estimated to be around 1,776,700, with some 80% living in rural areas.
</item 16>

<item 17>
Iran
Iran (/aɪˈræn/ or i/ɪˈrɑːn/; Persian: Irān – ایران‎‎ [ʔiːˈɾɒːn] ( listen)), also known as Persia (/ˈpɜːrʒə/ or /ˈpɜːrʃə/), officially the Islamic Republic of
Iran (جمهوری اسلامی ایران – Jomhuri ye Eslāmi ye Irān [d͡ʒomhuːˌɾije eslɒːˌmije ʔiːˈɾɒːn]), is a sovereign state in Western Asia. It is bordered to the
northwest by Armenia, the de facto Nagorno-Karabakh Republic, and Azerbaijan; to the north by Kazakhstan and Russia across the Caspian Sea; to the northeast by
Turkmenistan; to the east by Afghanistan and Pakistan; to the south by the Persian Gulf and the Gulf of Oman; and to the west by Turkey and Iraq.
</item 17>

<item 18>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 18>

<item 19>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 19>

<item 20>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 20>
=== END ITEM id=88ddedeb235f8077 ===

=== ITEM id=2554941b4e97c983 ===
Gold sentences and facts:
Sentence 0: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 0.0: Orlando furioso RV 819 is associated with Teatro San Angelo in Venice, 1714.
  Fact 0.1: Orlando furioso RV 819 is a three-act opera.
  Fact 0.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 0.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728) of 1727.
  Fact 0.4: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 0.5: Giovanni Alberto Ristori's 'Orlando furioso' was very successfully staged by Vivaldi and his father's 'impresa' in 1713.
  Fact 0.6: Music from Ristori's 'Orlando furioso' survives in a few fragments retained in the score of RV 819.
  Fact 0.7: Vivaldi's first cataloguer Peter Ryom did not assign the opera an RV number.
  Fact 0.8: Peter Ryom catalogued the opera as RV Anh. 84.
  Fact 0.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.
Sentence 1: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 1.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 1.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 1.2: The Black Death ravaged Europe for three years before it continued on into Russia.
  Fact 1.3: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 1.4: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 1.5: The London plague epidemics reduced London's population by 10 to 30% during those years.
  Fact 1.6: Over 10% of Amsterdam's population died in 1623-25, and again in 1635-36, 1655, and 1664.
  Fact 1.7: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 1.8: The plague of 1576-77 killed 50,000 in Venice, almost a third of the population.
  Fact 1.9: The Italian Plague of 1629-1631 was a late outbreak in central Europe.
  Fact 1.10: The Italian Plague of 1629-1631 is associated with troop movements during the Thirty Years' War.
  Fact 1.11: The Great Plague of Vienna in 1679 was a late outbreak in central Europe.
  Fact 1.12: Over 60% of Norway's population died in 1348-50.
  Fact 1.13: The last plague outbreak ravaged Oslo in 1654.
Sentence 2: La Silvia (RV 734) is an "dramma pastorale per musica" in three acts by Antonio Vivaldi to an Italian libretto by Enrico Bissari. It was first performed on 28 August 1721 at the Teatro Regio Ducale in Milan on the occasion of the birthday celebrations of the Austrian Empress Elisabeth Christine, wife of Emperor Charles VI of Austria.
  Fact 2.0: La Silvia (RV 734) is a 'dramma pastorale per musica' in three acts by Antonio Vivaldi.
  Fact 2.1: La Silvia has an Italian libretto by Enrico Bissari.
  Fact 2.2: La Silvia was first performed on 28 August 1721.
  Fact 2.3: La Silvia was first performed at the Teatro Regio Ducale in Milan.
  Fact 2.4: The first performance of La Silvia was on the occasion of the birthday celebrations of the Austrian Empress Elisabeth Christine.
  Fact 2.5: Elisabeth Christine was the wife of Emperor Charles VI of Austria.

Retrieved items:
<item 1>
Giovanni Cifolelli
Giovanni Cifolelli was an Italian mandolin virtuoso and dramatic composer whose date and place of birth are unknown. In 1764 he made his appearance in Paris as
a mandolin virtuoso and was highly esteemed, both as a performer and teacher. He published his "Method for the mandolin" while residing in Paris, which met with
great success throughout France, being the most popular of its period.
</item 1>

<item 2>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 2>

<item 3>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 3>

<item 4>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 4>

<item 5>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 5>

<item 6>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or the Plague, was one of the most devastating pandemics in human history, resulting in the
deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in several
forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects on the
course of European history.
</item 6>

<item 7>
Giovanni Battista Lampugnani
Giovanni Battista Lampugnani (c. 1708 – 2 June 1786) was an Italian composer, born in Milan. He studied in Naples where he made his debut as a composer of opera
in 1732. In 1743 he went to London to take over the Opera from Baldassare Galuppi at the King's Theatre, but he soon returned to Milan. Lampugnani later became
the "maestro al cembalo" (meaning "master of the harpsichord") in 1779 at the Teatro alla Scala.
</item 7>

<item 8>
Griselda (A. Scarlatti)
Griselda is an opera seria in three acts by the Italian composer Alessandro Scarlatti, the last of Scarlatti’s operas to survive completely today. The libretto
is by Apostolo Zeno, with revisions by an anonymous author. Zeno wrote his work in 1701 and it had already been set by Pollarolo and Antonio Maria Bononcini
(Albinoni, Giovanni Bononcini and Vivaldi would later produce versions). It is based on the story of Patient Griselda from Boccaccio's "Decameron". Scarlatti's
opera was first performed at the Teatro Capranica, Rome in January, 1721 with an all-male cast (five castratos and a tenor).
</item 8>

<item 9>
Luciano Comella
Luciano Francisco Comella (1751–1812) was a Spanish playwright. Author of more than two hundred plays, he was one of the most prolific dramatists of the late
eighteenth century.
</item 9>

<item 10>
Black Death
Other forms of plague have been implicated by modern scientists. The modern bubonic plague has a mortality rate of 30–75% and symptoms including fever of 38–41
°C (100–106 °F), headaches, painful aching joints, nausea and vomiting, and a general feeling of malaise. Left untreated, of those that contract the bubonic
plague, 80 percent die within eight days. Pneumonic plague has a mortality rate of 90 to 95 percent. Symptoms include fever, cough, and blood-tinged sputum. As
the disease progresses, sputum becomes free flowing and bright red. Septicemic plague is the least common of the three forms, with a mortality rate near 100%.
Symptoms are high fevers and purple skin patches (purpura due to disseminated intravascular coagulation). In cases of pneumonic and particularly septicemic
plague, the progress of the disease is so rapid that there would often be no time for the development of the enlarged lymph nodes that were noted as buboes.
</item 10>

<item 11>
Black Death
The historian Francis Aidan Gasquet wrote about the 'Great Pestilence' in 1893 and suggested that "it would appear to be some form of the ordinary Eastern or
bubonic plague". He was able to adopt the epidemiology of the bubonic plague for the Black Death for the second edition in 1908, implicating rats and fleas in
the process, and his interpretation was widely accepted for other ancient and medieval epidemics, such as the Justinian plague that was prevalent in the Eastern
Roman Empire from 541 to 700 CE.
</item 11>

<item 12>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or simply the Plague, was one of the most devastating pandemics in human history, resulting
in the deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in
several forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects
on the course of European history.
</item 12>

<item 13>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 13>

<item 14>
Black Death
It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of
reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary
by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually
extrapolated from figures from the clergy.
</item 14>

<item 15>
Black Death
The Black Death is thought to have originated in the arid plains of Central Asia, where it then travelled along the Silk Road, reaching Crimea by 1343. From
there, it was most likely carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships. Spreading throughout the
Mediterranean and Europe, the Black Death is estimated to have killed 30 -- 60% of Europe's total population. In total, the plague may have reduced the world
population from an estimated 450 million down to 350 -- 375 million in the 14th century. The world population as a whole did not recover to pre-plague levels
until the 17th century. The plague recurred occasionally in Europe until the 19th century.
</item 15>

<item 16>
Black Death
The plague disease, caused by Yersinia pestis, is enzootic (commonly present) in populations of fleas carried by ground rodents, including marmots, in various
areas including Central Asia, Kurdistan, Western Asia, Northern India and Uganda. Due to climate change in Asia, rodents began to flee the dried out grasslands
to more populated areas, spreading the disease. Nestorian graves dating to 1338 -- 1339 near Lake Issyk Kul in Kyrgyzstan have inscriptions referring to plague
and are thought by many epidemiologists to mark the outbreak of the epidemic, from which it could easily have spread to China and India. In October 2010,
medical geneticists suggested that all three of the great waves of the plague originated in China. In China, the 13th - century Mongol conquest caused a decline
in farming and trading. However, economic recovery had been observed at the beginning of the 14th century. In the 1330s, a large number of natural disasters and
plagues led to widespread famine, starting in 1331, with a deadly plague arriving soon after.
</item 16>

<item 17>
Black Death
In 1348, the plague spread so rapidly that before any physicians or government authorities had time to reflect upon its origins, about a third of the European
population had already perished. In crowded cities, it was not uncommon for as much as 50% of the population to die. The disease bypassed some areas, and the
most isolated areas were less vulnerable to contagion. Monks and priests were especially hard hit since they cared for victims of the Black Death.
</item 17>

<item 18>
Black Death
Medical knowledge had stagnated during the Middle Ages. The most authoritative account at the time came from the medical faculty in Paris in a report to the
king of France that blamed the heavens, in the form of a conjunction of three planets in 1345 that caused a "great pestilence in the air". This report became
the first and most widely circulated of a series of plague tracts that sought to give advice to sufferers. That the plague was caused by bad air became the most
widely accepted theory. Today, this is known as the Miasma theory. The word 'plague' had no special significance at this time, and only the recurrence of
outbreaks during the Middle Ages gave it the name that has become the medical term.
</item 18>

<item 19>
La Silvia
La Silvia (RV 734) is an "dramma pastorale per musica" in three acts by Antonio Vivaldi to an Italian libretto by Enrico Bissari. It was first performed on 28
August 1721 at the Teatro Regio Ducale in Milan on the occasion of the birthday celebrations of the Austrian Empress Elisabeth Christine, wife of Emperor
Charles VI of Austria.
</item 19>

<item 20>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 20>
=== END ITEM id=2554941b4e97c983 ===

=== ITEM id=e78e6a6d85fc6e7b ===
Gold sentences and facts:
Sentence 0: Andrew Lang  (31 March 1844 – 20 July 1912 ) was a Scottish poet, novelist, literary critic, and contributor to the field of anthropology. He is best known as a collector of folk and fairy tales. The Andrew Lang lectures at the University of St Andrews are named after him.
  Fact 0.0: Andrew Lang was born on 31 March 1844.
  Fact 0.1: Andrew Lang died on 20 July 1912.
  Fact 0.2: Andrew Lang was a Scottish poet.
  Fact 0.3: Andrew Lang was a Scottish novelist.
  Fact 0.4: Andrew Lang was a Scottish literary critic.
  Fact 0.5: Andrew Lang was a contributor to the field of anthropology.
  Fact 0.6: Andrew Lang is best known as a collector of folk and fairy tales.
  Fact 0.7: The Andrew Lang lectures at the University of St Andrews are named after Andrew Lang.
Sentence 1: Prince Prigio is a literary and comic fairy tale written by Andrew Lang in 1889, and illustrated by Gordon Browne. It draws in Lang's folklorist background for many tropes.
  Fact 1.0: Prince Prigio is a literary and comic fairy tale.
  Fact 1.1: Prince Prigio was written by Andrew Lang in 1889.
  Fact 1.2: Prince Prigio was illustrated by Gordon Browne.
  Fact 1.3: Prince Prigio draws in Andrew Lang's folklorist background for many tropes.

Retrieved items:
<item 1>
Afonso, Duke of Porto
Infante D. Afonso of Braganza, Duke of Porto (; 31 July 1865 in Palace of Ajuda, Lisbon – 21 February 1920 in Naples, Italy) was a Portuguese Infante of the
House of Braganza, the son of King Dom Luis I of Portugal and his wife, Dona Maria Pia of Savoy. From 1908 to the abolition of the Portuguese Monarchy in 1910
he was the Prince Royal of Portugal as heir presumptive to his nephew, King Dom Manuel II.
</item 1>

<item 2>
Prisdang
Prince Prisdang was born in Bangkok, as Prince Prisdang Chumsai, a grandson of Rama III. He was educated in Singapore and in England, subsequently graduated
with all the top awards from King's College London in 1876. The event was reported in "The Times" of London on 7 July that year.
</item 2>

<item 3>
Gaius Julius Priscus
Priscus was born in the Roman province of Syria, possibly in Damascus, son of a Julius Marinus a local Roman citizen, possibly of some importance. The name of
his mother is unknown, but his brother was Marcus Julius Philippus, later the Roman Emperor known as "Philip the Arab".
</item 3>

<item 4>
Liu Piguang
Liu Piguang (; died 154 BC) was the ninth son of Liu Fei and grandson of Emperor Gaozu of Han. When Liu Ze, Prince of Qi, died without an heir in 165 BC,
Emperor Wen of Han divided the Qi territory in the land among the living sons of Liu Fei. In 164, Piguang was named Prince of Jinan and received part of the
former Qi land. In 154 BC, he joined the Rebellion of the Seven States initiated by Liu Pi, Prince of Wu. Piguang was defeated and killed in battle with
generals Dou Ying and Zhou Yafu. His land was returned to Han and his title was abolished.
</item 4>

<item 5>
Emmanuel Louis Marie Guignard, vicomte de Saint-Priest
Emmanuel Louis Marie Guignard, vicomte de Saint-Priest (1789 – February 26, 1881), was a French politician and diplomat during the Bourbon Restoration. He was
the son of François-Emmanuel Guignard, comte de Saint-Priest, one of King Louis XVI of France's last ministers. Born during the opening days of the French
Revolution, he was the godson of Queen Marie Antoinette.
</item 5>

<item 6>
The Prince and the Pauper
The Prince and the Pauper is a novel by American author Mark Twain. It was first published in 1881 in Canada, before its 1882 publication in the United States.
The novel represents Twain's first attempt at historical fiction. Set in 1547, it tells the story of two young boys who are identical in appearance: Tom Canty,
a pauper who lives with his abusive father in Offal Court off Pudding Lane in London, and Prince Edward, son of King Henry VIII.
</item 6>

<item 7>
Bernard of Saxe-Weimar
Bernard of Saxe-Weimar (; 16 August 160418 July 1639) was a German prince and general in the Thirty Years' War.
</item 7>

<item 8>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 8>

<item 9>
Infante Henrique, Duke of Coimbra
D. Infante Henrique, Duke of Coimbra (6 November 1949 – 14 February 2017) was an Infante of Portugal and a member of the former Portuguese Royal Family as the
youngest son of Duarte Nuno, Duke of Braganza, and Princess Maria Francisca of Orléans-Braganza. Infante Henrique was fifth in the line of succession to the
former Portuguese throne at the time of his death. His elder brother, Duarte Pio, Duke of Braganza, is head of the House of Braganza, which ruled Portugal until
1910.
</item 9>

<item 10>
Delio Tessa
Delio Tessa (18 November 1886 – 21 September 1939) was an Italian poet from Milan. He is the most renowned writer in the Milanese dialect after Carlo Porta. The
originality of his poetry stands mostly in his expressionism and his satirical (both sad and ironical) way to depict Death. His masterpiece is "L'è el dì di
Mort, alegher!" ("It's the day of the Dead, be happy!", a collection of his lyrics, 1932). Stylistically, he uses massively "enjambements" and parentheticals;
he mixes Milanese dialect (a dialect of Western Lombard language spoken in the city and in the Hinterland) with Italian and foreign languages such as French and
English, making them rhyme, too.
</item 10>

<item 11>
Giovanni Gioseffo dal Sole
Giovanni Gioseffo dal Sole (10 December 1654 – 22 July 1719) was an Italian painter and engraver from Bologna, active in the late-Baroque period. Upon the death
of Carlo Cignani, Gioseffo dal Sole became among the most prominent painters in Bologna, described as the "Guido Moderno".
</item 11>

<item 12>
Švitrigaila
Švitrigaila was born to Algirdas, Grand Duke of Lithuania, and his second wife Uliana of Tver. His date of birth is unknown, but it is believed that he was the
youngest or second youngest son of Algirdas. He first appeared in politics in October 1382 when he witnessed the Treaty of Dubysa between his elder brother
Jogaila and the Teutonic Knights. Historians believe that would indicate that at the time Švitrigaila was no younger than 12 which would put his date of birth
sometime before 1370. In a complaint submitted to the Council of Florence, Švitrigaila claimed that he and Jogaila were favorite sons of Algirdas. Before his
death in 1377, Algirdas transferred his throne to Jogaila but made him swear to make Švitrigaila his heir. Jogaila's representatives did not outright deny the
arrangement and instead claimed that it had been modified by mutual agreement between the brothers.
</item 12>

<item 13>
Prince Prigio
Prince Prigio is a literary and comic fairy tale written by Andrew Lang in 1889, and illustrated by Gordon Browne. It draws in Lang's folklorist background for
many tropes.
</item 13>

<item 14>
Princeps pastorum
Princeps pastorum (Latin for 'Prince of the shepherds') is the title of an encyclical letter promulgated by Pope John XXIII on 28 November 1959. It is derived
from a biblical passage: I Peter 5:4. In its English translation the letter opens with the phrase "On the day when "the Prince of the shepherds" entrusted to Us
His lambs and sheep". It refers to Jesus Christ.
</item 14>

<item 15>
Griselda (A. Scarlatti)
Griselda is an opera seria in three acts by the Italian composer Alessandro Scarlatti, the last of Scarlatti’s operas to survive completely today. The libretto
is by Apostolo Zeno, with revisions by an anonymous author. Zeno wrote his work in 1701 and it had already been set by Pollarolo and Antonio Maria Bononcini
(Albinoni, Giovanni Bononcini and Vivaldi would later produce versions). It is based on the story of Patient Griselda from Boccaccio's "Decameron". Scarlatti's
opera was first performed at the Teatro Capranica, Rome in January, 1721 with an all-male cast (five castratos and a tenor).
</item 15>

<item 16>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 16>

<item 17>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 17>

<item 18>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 18>

<item 19>
A Prisoner of Birth
A Prisoner of Birth is a mystery novel by English author Jeffrey Archer, first published on 6 March 2008 by Macmillan. This book is a contemporary retelling of
Dumas's "The Count of Monte Cristo". The novel saw Archer return to the first place in the fiction best-seller list for the first time in a decade.
</item 19>

<item 20>
Pier Angelo Manzolli
Pier Angelo Manzolli was a name used for the author of the book "Zodiacus vitae", who is believed to be the Neapolitan poet Marcello Stellato, in Latin
Marcellus Palingenius Stellatus (born ca. 1500 - died in Cesena before 1551).
</item 20>
=== END ITEM id=e78e6a6d85fc6e7b ===

=== ITEM id=790d970c77d69796 ===
Gold sentences and facts:
Sentence 0: For the ancient Egyptians, green had very positive associations. The hieroglyph for green represented a growing papyrus sprout, showing the close connection between green, vegetation, vigor and growth. In wall paintings, the ruler of the underworld, Osiris, was typically portrayed with a green face, because green was the symbol of good health and rebirth. Palettes of green facial makeup, made with malachite, were found in tombs. It was worn by both the living and dead, particularly around the eyes, to protect them from evil. Tombs also often contained small green amulets in the shape of scarab beetles made of malachite, which would protect and give vigor to the deceased. It also symbolized the sea, which was called the "Very Green."
  Fact 0.0: For the ancient Egyptians, green had very positive associations.
  Fact 0.1: The hieroglyph for green represented a growing papyrus sprout.
  Fact 0.2: The hieroglyph for green showed the close connection between green, vegetation, vigor and growth.
  Fact 0.3: In wall paintings, Osiris, the ruler of the underworld, was typically portrayed with a green face.
  Fact 0.4: Green was the symbol of good health and rebirth for the ancient Egyptians.
  Fact 0.5: Palettes of green facial makeup, made with malachite, were found in tombs.
  Fact 0.6: Green facial makeup was worn by both the living and the dead, particularly around the eyes.
  Fact 0.7: Green facial makeup was worn to protect the wearer from evil.
  Fact 0.8: Tombs often contained small green malachite amulets in the shape of scarab beetles.
  Fact 0.9: The green malachite scarab amulets would protect and give vigor to the deceased.
  Fact 0.10: Green also symbolized the sea, which was called the 'Very Green.'
Sentence 1: Hapi, sometimes transliterated as Hapy, is one of the Four sons of Horus in ancient Egyptian religion, depicted in funerary literature as protecting the throne of Osiris in the Underworld. Hapi was the son of Heru-ur and Isis or Serqet. He is not to be confused with another god of the same name. He is commonly depicted with the head of a hamadryas baboon, and is tasked with protecting the lungs of the deceased, hence the common depiction of a hamadryas baboon head sculpted as the lid of the canopic jar that held the lungs. Hapi is in turn protected by the goddess Nephthys. When his image appears on the side of a coffin, he is usually aligned with the side intended to face north. When embalming practices changed during the Third Intermediate Period and the mummified organs were placed back inside the body, an amulet of Hapi would be included in the body cavity.
  Fact 1.0: Hapi, sometimes transliterated as Hapy, is one of the Four sons of Horus in ancient Egyptian religion.
  Fact 1.1: Hapi is depicted in funerary literature as protecting the throne of Osiris in the Underworld.
  Fact 1.2: Hapi was the son of Heru-ur and Isis or Serqet.
  Fact 1.3: Hapi is not to be confused with another god of the same name.
  Fact 1.4: Hapi is commonly depicted with the head of a hamadryas baboon.
  Fact 1.5: Hapi is tasked with protecting the lungs of the deceased.
  Fact 1.6: The hamadryas baboon head depicting Hapi is commonly sculpted as the lid of the canopic jar that held the lungs.
  Fact 1.7: Hapi is protected by the goddess Nephthys.
  Fact 1.8: When Hapi's image appears on the side of a coffin, he is usually aligned with the side intended to face north.
  Fact 1.9: When embalming practices changed during the Third Intermediate Period, the mummified organs were placed back inside the body.
  Fact 1.10: After that change, an amulet of Hapi would be included in the body cavity.

Retrieved items:
<item 1>
Hetepheres II
During the reign of Khufu, Hetepheres II married her brother, the Crown Prince Kawab, with whom she had at least one child, a daughter named Meresankh III.
After the death of her first husband, she married another of her brothers, Djedefra who later succeeded Khufu as king of Egypt.
</item 1>

<item 2>
Hapi (Son of Horus)
Hapi, sometimes transliterated as Hapy, is one of the Four sons of Horus in ancient Egyptian religion, depicted in funerary literature as protecting the throne
of Osiris in the Underworld. Hapi was the son of Heru-ur and Isis or Serqet. He is not to be confused with another god of the same name. He is commonly depicted
with the head of a hamadryas baboon, and is tasked with protecting the lungs of the deceased, hence the common depiction of a hamadryas baboon head sculpted as
the lid of the canopic jar that held the lungs. Hapi is in turn protected by the goddess Nephthys. When his image appears on the side of a coffin, he is usually
aligned with the side intended to face north. When embalming practices changed during the Third Intermediate Period and the mummified organs were placed back
inside the body, an amulet of Hapi would be included in the body cavity.
</item 2>

<item 3>
Kubera
Originally described as the chief of evil spirits in Vedic - era texts, Kubera acquired the status of a Deva (god) only in the Purana s and the Hindu epics. The
scriptures describe that Kubera once ruled Lanka, but was overthrown by his demon half - brother Ravana, later settling in the city of Alaka in the Himalayas.
Descriptions of the ``glory ''and`` splendours'' of Kubera's city are found in many scriptures.
</item 3>

<item 4>
Green
For the ancient Egyptians, green had very positive associations. The hieroglyph for green represented a growing papyrus sprout, showing the close connection
between green, vegetation, vigor and growth. In wall paintings, the ruler of the underworld, Osiris, was typically portrayed with a green face, because green
was the symbol of good health and rebirth. Palettes of green facial makeup, made with malachite, were found in tombs. It was worn by both the living and dead,
particularly around the eyes, to protect them from evil. Tombs also often contained small green amulets in the shape of scarab beetles made of malachite, which
would protect and give vigor to the deceased. It also symbolized the sea, which was called the "Very Green."
</item 4>

<item 5>
Ancient Egyptian deities
The first written evidence of deities in Egypt comes from the Early Dynastic Period (c. 3100–2686 BC). Deities must have emerged sometime in the preceding
Predynastic Period (before 3100 BC) and grown out of prehistoric religious beliefs. Predynastic artwork depicts a variety of animal and human figures. Some of
these images, such as stars and cattle, are reminiscent of important features of Egyptian religion in later times, but in most cases there is not enough
evidence to say whether the images are connected with deities. As  Egyptian society grew more sophisticated, clearer signs of religious activity appeared. The
earliest known temples appeared in the last centuries of the predynastic era, along with images that resemble the iconographies of known deities: the falcon
that represents Horus and several other gods, the crossed arrows that stand for Neith, and the enigmatic "Set animal" that represents Set.
</item 5>

<item 6>
Giza pyramid complex
The pyramids of Giza and others are thought to have been constructed to house the remains of the deceased Pharaohs who ruled over Ancient Egypt. A portion of
the Pharaoh's spirit called his ka was believed to remain with his corpse. Proper care of the remains was necessary in order for the ``former Pharaoh to perform
his new duties as king of the dead. ''. It's theorized the pyramid not only served as a tomb for the Pharaoh, but also as a storage pit for various items he
would need in the afterlife.`` The people of Ancient Egypt believed that death on Earth was the start of a journey to the next world. The embalmed body of the
King was entombed underneath or within the pyramid to protect it and allow his transformation and ascension to the afterlife.''
</item 6>

<item 7>
Osorkon III
Usermaatre Setepenamun Osorkon III Si-Ese was Pharaoh of Egypt in the 8th Century BC. He is the same person as the Crown Prince and High Priest of Amun Osorkon
B, son of Takelot II by his Great Royal Wife Karomama II. Prince Osorkon B is best attested by his Chronicle—which consists of a series of texts documenting his
activities at Thebes—on the Bubastite Portal at Karnak.  He later reigned as king Osorkon III in Upper Egypt for twenty-eight years after defeating the rival
forces of Pedubast I/Shoshenq VI who had apparently resisted the authority of his father here. Osorkon ruled the last five years of his reign in coregency with
his son, Takelot III, according to Karnak Nile Level Text No. 13. Osorkon III's formal titulary was long and elaborate: Usermaatre Setepenamun, Osorkon Si-Ese
Meryamun, Netjer-Heqa-waset.
</item 7>

<item 8>
Pinedjem I
Pinedjem I was the High Priest of Amun at Thebes in Ancient Egypt from 1070 to 1032 BC and the "de facto" ruler of the south of the country from 1054 BC. He was
the son of the High Priest Piankh. However, many Egyptologists today believe that the succession in the Amun priesthood actually ran from Piankh to Herihor to
Pinedjem I.
</item 8>

<item 9>
Hellenistic period
The worship of dynastic ruler cults was also a feature of this period, most notably in Egypt, where the Ptolemies adopted earlier Pharaonic practice, and
established themselves as god-kings. These cults were usually associated with a specific temple in honor of the ruler such as the Ptolemaieia at Alexandria and
had their own festivals and theatrical performances. The setting up of ruler cults was more based on the systematized honors offered to the kings (sacrifice,
proskynesis, statues, altars, hymns) which put them on par with the gods (isotheism) than on actual belief of their divine nature. According to Peter Green,
these cults did not produce genuine belief of the divinity of rulers among the Greeks and Macedonians. The worship of Alexander was also popular, as in the long
lived cult at Erythrae and of course, at Alexandria, where his tomb was located.
</item 9>

<item 10>
Upper and Lower Egypt
The two kingdoms of Upper and Lower Egypt were united c. 3000 BC, but each maintained its own regalia: the hedjet or White Crown for Upper Egypt and the deshret
or Red Crown for Lower Egypt. Thus, the pharaohs were known as the rulers of the Two Lands, and wore the pschent, a double crown, each half representing
sovereignty of one of the kingdoms. Ancient Egyptian tradition credited Menes, now believed to be the same as Narmer, as the king who united Upper and Lower
Egypt. On the Narmer Palette the king is depicted wearing the Red Crown in one scene and the White crown in another, and thereby showing his rule over both
Lands.
</item 10>
=== END ITEM id=790d970c77d69796 ===

=== ITEM id=38567f065e478101 ===
Gold sentences and facts:
Sentence 0: Year Player Sacks Team 1982 Doug Martin * 11.5 Minnesota Vikings Mark Gastineau * 19.0 New York Jets 1984 Mark Gastineau * 22.0 New York Jets 1985 Richard Dent 17.0 Chicago Bears 1986 Lawrence Taylor 20.5 New York Giants Reggie White 21.0 Philadelphia Eagles Reggie White 18.0 Philadelphia Eagles Chris Doleman 21.0 Minnesota Vikings Derrick Thomas 20.0 Kansas City Chiefs 1991 Pat Swilling 17.0 New Orleans Saints Clyde Simmons 19.0 Philadelphia Eagles Neil Smith 15.0 Kansas City Chiefs Kevin Greene 14.0 Pittsburgh Steelers 1995 Bryce Paup 17.5 Buffalo Bills Kevin Greene 14.5 Carolina Panthers John Randle 15.5 Minnesota Vikings 1998 Michael Sinclair 16.5 Seattle Seahawks 1999 Kevin Carter 17.0 St. Louis Rams 2000 La'Roi Glover 17.0 New Orleans Saints Michael Strahan 22.5 New York Giants 2002 Jason Taylor 18.5 Miami Dolphins 2003 Michael Strahan 18.5 New York Giants Dwight Freeney 16.0 Indianapolis Colts 2005 Derrick Burgess 16.0 Oakland Raiders 2006 Shawne Merriman 17.0 San Diego Chargers 2007 Jared Allen 15.5 Kansas City Chiefs 2008 DeMarcus Ware 20.0 Dallas Cowboys 2009 Elvis Dumervil 17.0 Denver Broncos DeMarcus Ware 15.5 Dallas Cowboys 2011 Jared Allen 22.0 Minnesota Vikings 2012 J.J. Watt 20.5 Houston Texans 2013 Robert Mathis 19.5 Indianapolis Colts 2014 Justin Houston 22.0 Kansas City Chiefs 2015 J.J. Watt 17.5 Houston Texans 2016 Vic Beasley 15.5 Atlanta Falcons 2017 Chandler Jones 17.0 Arizona Cardinals
  Fact 0.0: In 1982, Doug Martin, marked with an asterisk, recorded 11.5 sacks for the Minnesota Vikings.
  Fact 0.1: In 1982, Mark Gastineau, marked with an asterisk, recorded 19.0 sacks for the New York Jets.
  Fact 0.2: In 1984, Mark Gastineau, marked with an asterisk, recorded 22.0 sacks for the New York Jets.
  Fact 0.3: In 1985, Richard Dent recorded 17.0 sacks for the Chicago Bears.
  Fact 0.4: In 1986, Lawrence Taylor recorded 20.5 sacks for the New York Giants.
  Fact 0.5: In 1986, Reggie White recorded 21.0 sacks for the Philadelphia Eagles.
  Fact 0.6: In 1986, Reggie White recorded 18.0 sacks for the Philadelphia Eagles.
  Fact 0.7: In 1986, Chris Doleman recorded 21.0 sacks for the Minnesota Vikings.
  Fact 0.8: In 1986, Derrick Thomas recorded 20.0 sacks for the Kansas City Chiefs.
  Fact 0.9: In 1991, Pat Swilling recorded 17.0 sacks for the New Orleans Saints.
  Fact 0.10: In 1991, Clyde Simmons recorded 19.0 sacks for the Philadelphia Eagles.
  Fact 0.11: In 1991, Neil Smith recorded 15.0 sacks for the Kansas City Chiefs.
  Fact 0.12: In 1991, Kevin Greene recorded 14.0 sacks for the Pittsburgh Steelers.
  Fact 0.13: In 1995, Bryce Paup recorded 17.5 sacks for the Buffalo Bills.
  Fact 0.14: In 1995, Kevin Greene recorded 14.5 sacks for the Carolina Panthers.
  Fact 0.15: In 1995, John Randle recorded 15.5 sacks for the Minnesota Vikings.
  Fact 0.16: In 1998, Michael Sinclair recorded 16.5 sacks for the Seattle Seahawks.
  Fact 0.17: In 1999, Kevin Carter recorded 17.0 sacks for the St. Louis Rams.
  Fact 0.18: In 2000, La'Roi Glover recorded 17.0 sacks for the New Orleans Saints.
  Fact 0.19: In 2000, Michael Strahan recorded 22.5 sacks for the New York Giants.
  Fact 0.20: In 2002, Jason Taylor recorded 18.5 sacks for the Miami Dolphins.
  Fact 0.21: In 2003, Michael Strahan recorded 18.5 sacks for the New York Giants.
  Fact 0.22: In 2003, Dwight Freeney recorded 16.0 sacks for the Indianapolis Colts.
  Fact 0.23: In 2005, Derrick Burgess recorded 16.0 sacks for the Oakland Raiders.
  Fact 0.24: In 2006, Shawne Merriman recorded 17.0 sacks for the San Diego Chargers.
  Fact 0.25: In 2007, Jared Allen recorded 15.5 sacks for the Kansas City Chiefs.
  Fact 0.26: In 2008, DeMarcus Ware recorded 20.0 sacks for the Dallas Cowboys.
  Fact 0.27: In 2009, Elvis Dumervil recorded 17.0 sacks for the Denver Broncos.
  Fact 0.28: In 2009, DeMarcus Ware recorded 15.5 sacks for the Dallas Cowboys.
  Fact 0.29: In 2011, Jared Allen recorded 22.0 sacks for the Minnesota Vikings.
  Fact 0.30: In 2012, J.J. Watt recorded 20.5 sacks for the Houston Texans.
  Fact 0.31: In 2013, Robert Mathis recorded 19.5 sacks for the Indianapolis Colts.
  Fact 0.32: In 2014, Justin Houston recorded 22.0 sacks for the Kansas City Chiefs.
  Fact 0.33: In 2015, J.J. Watt recorded 17.5 sacks for the Houston Texans.
  Fact 0.34: In 2016, Vic Beasley recorded 15.5 sacks for the Atlanta Falcons.
  Fact 0.35: In 2017, Chandler Jones recorded 17.0 sacks for the Arizona Cardinals.
Sentence 1: Chandler James Jones (born February 27, 1990) is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL). Jones was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft. He played college football at Syracuse. He is the younger brother of current UFC Light Heavyweight Champion Jon Jones and of former National Football League (NFL) player Arthur Jones.
  Fact 1.0: Chandler James Jones was born on February 27, 1990.
  Fact 1.1: Chandler James Jones is an American football outside linebacker.
  Fact 1.2: Chandler James Jones plays for the Arizona Cardinals of the National Football League (NFL).
  Fact 1.3: Chandler Jones was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft.
  Fact 1.4: Chandler Jones played college football at Syracuse.
  Fact 1.5: Chandler Jones is the younger brother of current UFC Light Heavyweight Champion Jon Jones.
  Fact 1.6: Chandler Jones is the younger brother of former National Football League (NFL) player Arthur Jones.

Retrieved items:
<item 1>
National Football League team captains
Players who have been named a team captain typically have a ``C ''patch on their jerseys. There is a standard design used by all teams participating in the
captaincy program. The patches are in team colors and are worn on the front left or right breast (depending on other patches, etc. worn by the specific team).
The number of stars filled in on the patch represents the number of consecutive years that player has been named captain by that team. If they've been named
captain for longer than four years, the`` C'' on the patch is gold. Some teams (e.g. Pittsburgh and New England) do not have this patch on their jerseys but
still designate captains. In the case of the Green Bay Packers, they would use weekly captains during the regular season, but would switch to assigning captains
whenever they qualify for the playoffs.
</item 1>

<item 2>
Clay Matthews Jr.
He was also the oldest player to record a sack at 40 years, 282 days. Matthews was one of the first players to negotiate a large contract going into the NFL.
</item 2>

<item 3>
Jeremy Staat
Jeremy Ray Staat (born October 10, 1976) is a former American football defensive end who played for the Pittsburgh Steelers from 1998 and the St. Louis Rams for
two games in 2003. He also played for the Los Angeles Avengers arena football team. He is a United States Marine, and has served in Iraq.
</item 3>

<item 4>
List of National Football League annual sacks leaders
Louis Rams 2000 La'Roi Glover 17.0 New Orleans Saints Michael Strahan 22.5 New York Giants 2002 Jason Taylor 18.5 Miami Dolphins 2003 Michael Strahan 18.5 New
York Giants Dwight Freeney 16.0 Indianapolis Colts 2005 Derrick Burgess 16.0 Oakland Raiders 2006 Shawne Merriman 17.0 San Diego Chargers 2007 Jared Allen 15.5
Kansas City Chiefs 2008 DeMarcus Ware 20.0 Dallas Cowboys 2009 Elvis Dumervil 17.0 Denver Broncos DeMarcus Ware 15.5 Dallas Cowboys 2011 Jared Allen 22.0
Minnesota Vikings 2012 J.J. Watt 20.5 Houston Texans 2013 Robert Mathis 19.5 Indianapolis Colts 2014 Justin Houston 22.0 Kansas City Chiefs 2015 J.J. Watt 17.5
Houston Texans 2016 Vic Beasley 15.5 Atlanta Falcons 2017 Chandler Jones 17.0 Arizona Cardinals
</item 4>

<item 5>
Chandler Jones
Chandler James Jones (born February 27, 1990) is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL). Jones
was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft. He played college football at Syracuse. He is the younger brother of
current UFC Light Heavyweight Champion Jon Jones and of former National Football League (NFL) player Arthur Jones.
</item 5>

<item 6>
Dorian Smith
Undrafted after two years at Oregon State University, Smith spent three weeks on the Winnipeg Blue Bombers' practice roster in 2008. On February 27, 2009, Smith
signed as a free agent with the Blue Bombers and played 36 games for the blue and gold. He recorded 8 sacks in his rookie season in 2009 and was the Bombers in
2010 when they led the CFL in sacks.
</item 6>

<item 7>
Richard Tardits
Richard Tardits (born July 30, 1965), is a former American football linebacker for the New England Patriots of the National Football League, and a former rugby
player for the United States national rugby union team. He held the record for most sacks in a career at the University of Georgia, until surpassed by David
Pollack in 2004, and he was referred to as 'Le Sack' by fans because of his French birth.
</item 7>

<item 8>
List of National Football League annual sacks leaders
Year Player Sacks Team 1982 Doug Martin * 11.5 Minnesota Vikings Mark Gastineau * 19.0 New York Jets 1984 Mark Gastineau * 22.0 New York Jets 1985 Richard Dent
17.0 Chicago Bears 1986 Lawrence Taylor 20.5 New York Giants Reggie White 21.0 Philadelphia Eagles Reggie White 18.0 Philadelphia Eagles Chris Doleman 21.0
Minnesota Vikings Derrick Thomas 20.0 Kansas City Chiefs 1991 Pat Swilling 17.0 New Orleans Saints Clyde Simmons 19.0 Philadelphia Eagles Neil Smith 15.0 Kansas
City Chiefs Kevin Greene 14.0 Pittsburgh Steelers 1995 Bryce Paup 17.5 Buffalo Bills Kevin Greene 14.5 Carolina Panthers John Randle 15.5 Minnesota Vikings 1998
Michael Sinclair 16.5 Seattle Seahawks 1999 Kevin Carter 17.0 St.
</item 8>

<item 9>
2017 NFL season
The 2017 regular season's 256 games will be played over a 17 - week schedule which began on September 7. Each of the league's 32 teams plays a 16 - game
schedule, with one bye week for each team. The slate also features games on Monday nights. There are games played on Thursday, including the National Football
League Kickoff game in prime time on September 7 and games on Thanksgiving Day. The regular season will conclude with a full slate of 16 games on Sunday,
December 31, all of which will be intra -- division matchups, as it has been since 2010.
</item 9>

<item 10>
Clay Matthews Jr.
Matthews was drafted by the Browns out of the University of Southern California with the 12th pick in the first round of the 1978 NFL Draft. Clay was a four -
time Pro Bowler for Cleveland and was a cornerstone of the defense for well over a decade. In 1984, Clay recorded 12.0 sacks. He was present at the infamous
Browns playoff losses known as Red Right 88, The Drive, and The Fumble, that kept some very good teams from appearing in a Super Bowl. One of his most memorable
moments as a Brown was in a playoff game against the Bills on January 6, 1990. Jim Kelly and the high flying Bills offense came to Cleveland for a memorable
shootout. With only seconds left in the 4th quarter and clinging to a 34 - 30 lead, Matthews intercepted a Kelly pass on the Brown's two yard line to seal a
Cleveland victory. After the 1993 season, Clay became an Atlanta Falcon. In 1995 at the age of 39, Matthews started all 16 games for the Falcons.
</item 10>
=== END ITEM id=38567f065e478101 ===

=== ITEM id=084c527694571577 ===
Gold sentences and facts:
Sentence 0: "Groovy Little Summer Song" is a song co-written recorded by American country music artist James Otto. It was released in March 2010 as the first single from his album "Shake What God Gave Ya". The song was written by Otto, Al Anderson and Carson Chamberlain.
  Fact 0.0: 'Groovy Little Summer Song' is a song co-written and recorded by American country music artist James Otto.
  Fact 0.1: 'Groovy Little Summer Song' was released in March 2010.
  Fact 0.2: 'Groovy Little Summer Song' was the first single from James Otto's album 'Shake What God Gave Ya'.
  Fact 0.3: 'Groovy Little Summer Song' was written by James Otto, Al Anderson and Carson Chamberlain.
Sentence 1: Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
  Fact 1.0: Sunset Man is the second studio album from American country music singer James Otto.
  Fact 1.1: Sunset Man was released April 8, 2008 on Warner Bros. Records.
  Fact 1.2: The lead-off single from Sunset Man, 'Just Got Started Lovin' You', reached Number One on the Billboard Hot Country Songs charts in May 2008.
  Fact 1.3: The singles 'For You' and 'These Are the Good Ole Days' followed the lead-off single.
  Fact 1.4: 'For You' and 'These Are the Good Ole Days' both peaked in the mid-30s.
  Fact 1.5: As of May 2010, Sunset Man has sold 389,000 according to Nielsen SoundScan.
Sentence 2: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 2.0: Warner Bros. Records has parent company Warner Music Group.
  Fact 2.1: Warner Bros. Records was founded March 19, 1958.
  Fact 2.2: Warner Bros. Records was founded by James Conkling.
  Fact 2.3: Warner Bros. Records is self-distributed in the US.
  Fact 2.4: WEA International distributes Warner Bros. Records outside the US.
  Fact 2.5: Rhino Entertainment Company distributes Warner Bros. Records re-issues.
  Fact 2.6: Warner Bros. Records has various genres.
  Fact 2.7: Warner Bros. Records has country of origin United States.
  Fact 2.8: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 2.9: Warner Bros. Records has the official website warnerbrosrecords.com.

Retrieved items:
<item 1>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 1>

<item 2>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 2>

<item 3>
Groovy Little Summer Song
"Groovy Little Summer Song" is a song co-written recorded by American country music artist James Otto. It was released in March 2010 as the first single from
his album "Shake What God Gave Ya". The song was written by Otto, Al Anderson and Carson Chamberlain.
</item 3>

<item 4>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 4>

<item 5>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 5>

<item 6>
Pretty/Groovy
Pretty/Groovy is an album by jazz trumpeter Chet Baker recorded in 1953 and 1954 (with one track from 1957) and released on the World Pacific label in 1958. The
album compiles tracks previously released on the 1953 10 inch LP "Chet Baker Quartet featuring Russ Freeman" along with previously unissued recordings.
</item 6>

<item 7>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 7>

<item 8>
Graeme Goodall
Graeme Goodall (1932 – 3 December 2014) was an Australian recording engineer and record label owner who was a key figure in the early days of Jamaica's
recording industry, constructing several of the Island's studios, co-founding Island Records, and operating other labels in the United Kingdom releasing
Jamaican music.
</item 8>

<item 9>
Groovin' with Golson
Groovin' with Golson is the sixth album by saxophonist Benny Golson featuring performances recorded in 1959 and originally released on the New Jazz label.
</item 9>

<item 10>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 10>

<item 11>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 11>

<item 12>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 12>

<item 13>
Groovy Situation
"Groovy Situation" is a 1969 song written by Russell Lewis and Herman Davis, and first recorded by Mel and Tim. It became a hit single when recorded by Gene
Chandler on Mercury Records in 1970, in a version produced by Chandler.
</item 13>

<item 14>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 14>

<item 15>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 15>

<item 16>
Summer Soft
Summer Soft is an album by American trumpeter Blue Mitchell recorded in 1977 and released on the Impulse! label in 1978.
</item 16>

<item 17>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 17>

<item 18>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 18>

<item 19>
Groovy Decay
In 2007, Yep Roc Records remastered "Groovy Decay" and made it available exclusively as a digital download on its website. The download includes the bonus
tracks, "How Do You Work this Thing?", "It Was the Night", and "Falling Leaves", as well as demo versions of four of the album's tracks as previously issued on
"Groovy Decoy". The demo of "Midnight Fish" is the only "Groovy Decoy" track not included on this re-issue.
</item 19>

<item 20>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 20>
=== END ITEM id=084c527694571577 ===
