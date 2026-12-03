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

=== ITEM id=c0c3f7d1377d1c51 ===
Gold sentences and facts:
Sentence 0: Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on three of the cuts and playing piano throughout.
  Fact 0.0: Oh Yeah is a 1962 album by jazz musician Charles Mingus.
  Fact 0.1: Oh Yeah was recorded in 1961.
  Fact 0.2: On Oh Yeah, the leader Charles Mingus is mainly known as a bassist and composer.
  Fact 0.3: On Oh Yeah, Mingus sings on three of the cuts.
  Fact 0.4: On Oh Yeah, Mingus plays piano throughout.
Sentence 1: At the University of Arizona, where records have been kept since 1894, the record maximum temperature was 115 °F (46 °C) on June 19, 1960, and July 28, 1995, and the record minimum temperature was 6 °F (−14 °C) on January 7, 1913. There are an average of 150.1 days annually with highs of 90 °F (32 °C) or higher and an average of 26.4 days with lows reaching or below the freezing mark. Average annual precipitation is 11.15 in (283 mm). There is an average of 49 days with measurable precipitation. The wettest year was 1905 with 24.17 in (614 mm) and the driest year was 1924 with 5.07 in (129 mm). The most precipitation in one month was 7.56 in (192 mm) in July 1984. The most precipitation in 24 hours was 4.16 in (106 mm) on October 1, 1983. Annual snowfall averages 0.7 in (1.8 cm). The most snow in one year was 7.2 in (18 cm) in 1987. The most snow in one month was 6.0 in (15 cm) in January 1898 and March 1922.
  Fact 1.0: Records have been kept at the University of Arizona since 1894.
  Fact 1.1: The record maximum temperature at the University of Arizona was 115 °F (46 °C) on June 19, 1960, and on July 28, 1995.
  Fact 1.2: The record minimum temperature at the University of Arizona was 6 °F (−14 °C) on January 7, 1913.
  Fact 1.3: The University of Arizona averages 150.1 days annually with highs of 90 °F (32 °C) or higher.
  Fact 1.4: The University of Arizona averages 26.4 days annually with lows reaching or below freezing.
  Fact 1.5: Average annual precipitation at the University of Arizona is 11.15 in (283 mm).
  Fact 1.6: There is an average of 49 days with measurable precipitation at the University of Arizona.
  Fact 1.7: The wettest year at the University of Arizona was 1905, with 24.17 in (614 mm).
  Fact 1.8: The driest year at the University of Arizona was 1924, with 5.07 in (129 mm).
  Fact 1.9: The most precipitation in one month at the University of Arizona was 7.56 in (192 mm) in July 1984.
  Fact 1.10: The most precipitation in 24 hours at the University of Arizona was 4.16 in (106 mm) on October 1, 1983.
  Fact 1.11: Annual snowfall at the University of Arizona averages 0.7 in (1.8 cm).
  Fact 1.12: The most snow in one year at the University of Arizona was 7.2 in (18 cm) in 1987.
  Fact 1.13: The most snow in one month at the University of Arizona was 6.0 in (15 cm), in January 1898 and in March 1922.
Sentence 2: Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix. It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
  Fact 2.0: Tucson is located 118 mi (190 km) southeast of Phoenix.
  Fact 2.1: Tucson is located 60 mi (97 km) north of the United States–Mexico border.
  Fact 2.2: The 2010 United States Census put Tucson's population at 520,116.
  Fact 2.3: The 2010 United States Census put the Tucson metropolitan area population at 980,263.
  Fact 2.4: In 2009, Tucson ranked as the 32nd largest city in the United States.
  Fact 2.5: In 2009, Tucson ranked as the 52nd largest metropolitan area in the United States.
  Fact 2.6: Tucson is a major city in the Arizona Sun Corridor.
  Fact 2.7: Tucson is the largest city in southern Arizona.
  Fact 2.8: Tucson is the second largest city in Arizona after Phoenix.
  Fact 2.9: Tucson is the largest city in the area of the Gadsden Purchase.
  Fact 2.10: As of 2015, the Greater Tucson Metro area has exceeded a population of 1 million.
Sentence 3: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 3.0: Charles Mingus was born in Nogales, Arizona.
  Fact 3.1: His father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 3.2: Mingus was largely raised in the Watts area of Los Angeles.
  Fact 3.3: His maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 3.4: His maternal grandmother was an African-American from the southern United States.
  Fact 3.5: Mingus was the third great-grandson of the family's founding patriarch.
  Fact 3.6: By most accounts, the family's founding patriarch was a German immigrant.
  Fact 3.7: His ancestors included German American, African American, and Native American people.

Retrieved items:
<item 1>
Show Your Bones
Show Your Bones is the second studio album by American indie rock band Yeah Yeah Yeahs, released on March 22, 2006 by Interscope Records. The album was
nominated for a Grammy Award for Best Alternative Music Album in 2007.
</item 1>

<item 2>
Plymouth
Rainfall tends to be associated with Atlantic depressions or with convection. The Atlantic depressions are more vigorous in autumn and winter and most of the
rain which falls in those seasons in the south-west is from this source. Average annual rainfall is around 980 millimetres (39 in). November to March have the
highest mean wind speeds, with June to August having the lightest winds. The predominant wind direction is from the south-west.
</item 2>

<item 3>
Climate of Oregon
The Pacific Ocean, the moisture - laden air above it, and the storms moving from it over the Oregon coast, are major factors in the state's precipitation
patterns. As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply, cools, and loses moisture through condensation, which
produces heavy rain. The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in these coastal mountains. At lower
elevations along the coast, orographic precipitation is less intense but still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
</item 3>

<item 4>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 4>

<item 5>
Oh Yeah (Charles Mingus album)
Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on
three of the cuts and playing piano throughout.
</item 5>

<item 6>
Geography of the United States
In central portions of the U.S., tornadoes are more common than anywhere else on Earth and touch down most commonly in the spring and summer. Deadly and
destructive hurricanes occur almost every year along the Atlantic seaboard and the Gulf of Mexico. The Appalachian region and the Midwest experience the worst
floods, though virtually no area in the U.S. is immune to flooding. The Southwest has the worst droughts; one is thought to have lasted over 500 years and to
have hurt Ancestral Pueblo peoples. The West is affected by large wildfires each year.
</item 6>

<item 7>
State fair
The largest attendance at a state fair in the USA is in Texas attracting an estimated 2,000,000 people annually. The largest average per day attendance is at
the Minnesota State Fair averaging just under 200,000 people per day.
</item 7>

<item 8>
Pennsylvania
Pennsylvania is the 33rd - largest state by area, and the 6th-most populous state according to the last official US census count in 2010. It is the 9th-most
densely populated of the 50 states. Pennsylvania's two most populous cities are Philadelphia (1,567,872), and Pittsburgh (303,625). The state capital and its
10th largest city is Harrisburg. Pennsylvania has 140 miles (225 km) of waterfront along Lake Erie and the Delaware Estuary.
</item 8>

<item 9>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 9>

<item 10>
New York City
Winters are cold and damp, and prevailing wind patterns that blow offshore minimize the moderating effects of the Atlantic Ocean; yet the Atlantic and the
partial shielding from colder air by the Appalachians keep the city warmer in the winter than inland North American cities at similar or lesser latitudes such
as Pittsburgh, Cincinnati, and Indianapolis. The daily mean temperature in January, the area's coldest month, is 32.6 °F (0.3 °C); however, temperatures usually
drop to 10 °F (−12 °C) several times per winter, and reach 50 °F (10 °C) several days each winter month. Spring and autumn are unpredictable and can range from
chilly to warm, although they are usually mild with low humidity. Summers are typically warm to hot and humid, with a daily mean temperature of 76.5 °F (24.7
°C) in July and an average humidity level of 72%. Nighttime conditions are often exacerbated by the urban heat island phenomenon, while daytime temperatures
exceed 90 °F (32 °C) on average of 17 days each summer and in some years exceed 100 °F (38 °C).
</item 10>
=== END ITEM id=c0c3f7d1377d1c51 ===

=== ITEM id=85015604f0dde222 ===
Gold sentences and facts:
Sentence 0: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 0.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 0.1: The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia.
  Fact 0.2: From the mid-18th century, the Al Saud were imbued with the religious zeal of the Wahhabi Islamic movement.
  Fact 0.3: From the mid-18th century, the Al Saud became aggressively expansionist.
  Fact 0.4: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 0.5: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 0.6: The wars of conquest resulted in Abdulaziz establishing the Kingdom of Saudi Arabia in 1930.
Sentence 1: The association was founded in spring 1983 by Yehuda Meir Indor and Cantors. Aharon Davidi, an Israeli general, was invited to be the first director of the organisation. Most of the volunteers arrived in Israel as part of the organization from the United States and from France. Volunteers are employed in a few weeks the IDF workshops – usually related jobs in maintenance and Logistics. Most volunteers from the US come in groups organized by a US-based non-profit organization Volunteers for Israel. However, Sar-El had 881 volunteers from the United States in 2015.
  Fact 1.0: The association was founded in spring 1983.
  Fact 1.1: The association was founded by Yehuda Meir Indor and Cantors.
  Fact 1.2: Aharon Davidi, an Israeli general, was invited to be the first director of the organisation.
  Fact 1.3: Most of the volunteers arrived in Israel as part of the organization from the United States and from France.
  Fact 1.4: Volunteers are employed for a few weeks in the IDF workshops.
  Fact 1.5: The volunteer jobs in the IDF workshops are usually related to maintenance and logistics.
  Fact 1.6: Most volunteers from the US come in groups organized by a US-based non-profit organization, Volunteers for Israel.
  Fact 1.7: Sar-El had 881 volunteers from the United States in 2015.
Sentence 2: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 2.0: Israel, officially the State of Israel, is a sovereign state in Western Asia.
  Fact 2.1: Israel's name is pronounced /ˈɪzreɪəl/ or /ˈɪzriːəl/.
  Fact 2.2: Israel's Hebrew name is יִשְׂרָאֵל, transliterated Yisrā'el.
  Fact 2.3: Israel's Arabic name is إِسْرَائِيل, transliterated Isrāʼīl.
  Fact 2.4: Israel's official Hebrew name is מְדִינַת יִשְׂרָאֵל, transliterated Medīnat Yisrā'el.
  Fact 2.5: Israel's official Arabic name is دولة إِسْرَائِيل, transliterated Dawlat Isrāʼīl.
  Fact 2.6: Israel is situated in the Middle East.
  Fact 2.7: Israel is at the southeastern shore of the Mediterranean Sea.
  Fact 2.8: Israel is at the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 2.9: Israel shares land borders with Lebanon to the north.
  Fact 2.10: Israel shares a land border with Syria in the northeast.
  Fact 2.11: Israel shares a land border with Jordan on the east.
  Fact 2.12: Israel shares land borders with the Palestinian territories to the east and west, respectively.
  Fact 2.13: The Palestinian territories comprise the West Bank and Gaza Strip.
  Fact 2.14: The Palestinian territories are claimed by the State of Palestine.
  Fact 2.15: The Palestinian territories are partially controlled by Israel.
  Fact 2.16: Israel shares a land border with Egypt to the southwest.
  Fact 2.17: Israel contains geographically diverse features within its relatively small area.
  Fact 2.18: Israel's financial and technology center is Tel Aviv.
  Fact 2.19: Jerusalem is Israel's self-designated capital.
  Fact 2.20: Jerusalem is the most populous individual city under Israel's governmental administration.
  Fact 2.21: Israeli sovereignty over Jerusalem is internationally unrecognized.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 3.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 3.4: The Kingdom of Saudi Arabia has extensive coastlines on the Persian Gulf and the Red Sea.
  Fact 3.5: The Kingdom of Saudi Arabia's coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and the Suez Canal.
  Fact 3.6: The Kingdom of Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 3.7: Most of the Kingdom of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.8: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.9: Because the boundaries are undefined, the exact size of the Kingdom of Saudi Arabia remains unknown.
  Fact 3.10: The Saudi government estimates the country's size at 2,217,949 square kilometres.
  Fact 3.11: Other reputable estimates place the country's size between 2,149,690 and 2,240,000 square kilometres.
  Fact 3.12: Less than 1% of the total area of the Kingdom of Saudi Arabia is suitable for cultivation.
  Fact 3.13: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.

Retrieved items:
<item 1>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 1>

<item 2>
Iran
Iran (/aɪˈræn/ or i/ɪˈrɑːn/; Persian: Irān – ایران‎‎ [ʔiːˈɾɒːn] ( listen)), also known as Persia (/ˈpɜːrʒə/ or /ˈpɜːrʃə/), officially the Islamic Republic of
Iran (جمهوری اسلامی ایران – Jomhuri ye Eslāmi ye Irān [d͡ʒomhuːˌɾije eslɒːˌmije ʔiːˈɾɒːn]), is a sovereign state in Western Asia. It is bordered to the
northwest by Armenia, the de facto Nagorno-Karabakh Republic, and Azerbaijan; to the north by Kazakhstan and Russia across the Caspian Sea; to the northeast by
Turkmenistan; to the east by Afghanistan and Pakistan; to the south by the Persian Gulf and the Gulf of Oman; and to the west by Turkey and Iraq.
</item 2>

<item 3>
Graph query row:
organization: Sar-El
country: Israel
region: None
formation_event: None
formation_date: None
</item 3>

<item 4>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 4>

<item 5>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 5>

<item 6>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 6>

<item 7>
Iran
Iran has an area of 1,648,195 km2 (636,372 sq mi). Iran lies between latitudes 24° and 40° N, and longitudes 44° and 64° E. Its borders are with Azerbaijan (611
km or 380 mi, with Azerbaijan-Naxcivan exclave, 179 km or 111 mi) and Armenia (35 km or 22 mi) to the north-west; the Caspian Sea to the north; Turkmenistan
(992 km or 616 mi) to the north-east; Pakistan (909 km or 565 mi) and Afghanistan (936 km or 582 mi) to the east; Turkey (499 km or 310 mi) and Iraq (1,458 km
or 906 mi) to the west; and finally the waters of the Persian Gulf and the Gulf of Oman to the south.
</item 7>

<item 8>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 8>

<item 9>
Geography of Saudi Arabia
The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen.
Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The
kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly
two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size
of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and
2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the
towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
</item 9>

<item 10>
Caucasus Governorate
Caucasus Governorate (, "Kavkazskaya guberniya") was an administrative division (a "guberniya") of the Russian Empire, which existed from 1802 until 1822. Its
seat was located in Georgiyevsk. The governorate was located in the south of the European part of the Russian Empire. In 1822, the governorate was abolished and
transformed into Caucasus Oblast, with the administrative center in Stavropol.
</item 10>
=== END ITEM id=85015604f0dde222 ===

=== ITEM id=a63740a904734fc3 ===
Gold sentences and facts:
Sentence 0: Although the intensity of the bombing was not as great as prewar expectations so an equal comparison is impossible, no psychiatric crisis occurred because of the Blitz even during the period of greatest bombing of September 1940. An American witness wrote "By every test and measure I am able to apply, these people are staunch to the bone and won't quit ... the British are stronger and in a better position than they were at its beginning". People referred to raids as if they were weather, stating that a day was "very blitzy".:75,261 However, another American who visited Britain, the publisher Ralph Ingersoll, wrote soon after the Blitz eased on 15 September that:
  Fact 0.0: The intensity of the bombing in the Blitz was not as great as prewar expectations.
  Fact 0.1: An equal comparison of the Blitz bombing to prewar expectations is impossible.
  Fact 0.2: No psychiatric crisis occurred because of the Blitz, even during the period of greatest bombing of September 1940.
  Fact 0.3: An American witness wrote "By every test and measure I am able to apply, these people are staunch to the bone and won't quit ... the British are stronger and in a better position than they were at its beginning".
  Fact 0.4: People referred to raids as if they were weather.
  Fact 0.5: People stated that a day was "very blitzy".
  Fact 0.6: Ralph Ingersoll, an American publisher who visited Britain, wrote soon after the Blitz eased on 15 September.
Sentence 1: One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
  Fact 1.0: One key measure is the real median level.
  Fact 1.1: The real median level means half of households have income above that level and half below, adjusted for inflation.
  Fact 1.2: According to the Census, the real median level was $59,039 in 2016.
  Fact 1.3: The real median level in 2016 was a record high.
  Fact 1.4: The two-year percentage increase in the real median level was the largest on record.

Retrieved items:
<item 1>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 1>

<item 2>
Switzerland
Switzerland has a stable, prosperous and high-tech economy and enjoys great wealth, being ranked as the wealthiest country in the world per capita in multiple
rankings. In 2011 it was ranked as the wealthiest country in the world in per capita terms (with "wealth" being defined to include both financial and
non-financial assets), while the 2013 Credit Suisse Global Wealth Report showed that Switzerland was the country with the highest average wealth per adult in
2013. It has the world's nineteenth largest economy by nominal GDP and the thirty-sixth largest by purchasing power parity. It is the twentieth largest
exporter, despite its small size. Switzerland has the highest European rating in the Index of Economic Freedom 2010, while also providing large coverage through
public services. The nominal per capita GDP is higher than those of the larger Western and Central European economies and Japan. If adjusted for purchasing
power parity, Switzerland ranks 8th in the world in terms of GDP per capita, according to the World Bank and IMF (ranked 15th according to the CIA
Worldfactbook).
</item 2>

<item 3>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 3>

<item 4>
Modern history
It is possible that around 62 million people died in the war; estimates vary greatly. About 60% of all casualties were civilians, who died as a result of
disease, starvation, genocide (in particular, the Holocaust), and aerial bombing. The former Soviet Union and China suffered the most casualties. Estimates
place deaths in the Soviet Union at around 23 million, while China suffered about 10 million. No country lost a greater portion of its population than Poland:
approximately 5.6 million, or 16%, of its pre-war population of 34.8 million died.
</item 4>

<item 5>
Milwaukee
The median income for a household in the city is $32,216, and the median income for a family is $37,879. Males have a median income of $32,244 versus $26,013
for females. The per capita income for the city is $16,181. 21.3% of the population and 17.4% of families are below the poverty line. In 2010, rent increased an
averaged 3% for home renters in Milwaukee. Out of the total population, 31.6% of those under the age of 18 and 11.0% of those 65 and older are living below the
poverty line.
</item 5>

<item 6>
Strike of the 100,000
The Strike of the 100,000 () was an 8-day strike in German-occupied Belgium which took place from 10–18 May 1941. It was led by Julien Lahaut, head of the
Belgian Communist Party ("Parti Communiste de Belgique" or PCB), even though the Nazi—Soviet Pact was still in force. The object of the strike was to demand a
wage increase though it was also an act of passive resistance to the German occupation.
</item 6>

<item 7>
Income in the United Kingdom
According to the OECD the average household net - adjusted disposable income per capita is $27,029 a year (in USD, ranked 14 / 36 OECD countries), the average
household net financial wealth per capita is estimated at $60,778 (in USD, ranked 8 / 36), and the average net - adjusted disposable income of the top 20% of
the population is an estimated $57,010 a year, whereas the bottom 20% live on an estimated $10,195 a year giving a ratio of 5.6 (in USD, ranked 25 / 36).
</item 7>

<item 8>
Blumberg
Doggererz mine was reopened and ore extracted once again from 1934 to 1942, the time of the National Socialist German Workers' Party, Nazi Germany. In Nazi
Germany itself and throughout German-occupied Europe the use of Forced labour under German rule during World War II was widespread, and Blumberg has a memorial
honoring these workers as also in Doggererz AG "Zwangsarbeiter" were used as miners.
</item 8>

<item 9>
Strategic bombing during World War II
Strategic bombing during World War II began on 1 September 1939 when Germany invaded Poland and the Luftwaffe (German Air Force) began bombing cities and the
civilian population in Poland in an indiscriminate aerial bombardment campaign. As the war continued to expand, bombing by both the Axis and the Allies
increased significantly. The RAF began bombing Germany in March 1940. In September 1940, the Luftwaffe began targeting British cities in 'The Blitz'. After the
beginning of Operation Barbarossa in June 1941, the Luftwaffe attacked Soviet cities and infrastructure. From 1942 onward, the British bombing campaign against
Germany became less restrictive and increasingly targeted industrial sites and eventually, civilian areas. When the United States began flying bombing missions
against Germany, it reinforced these efforts and controversial firebombings were carried out against Hamburg (1943), Dresden (1945), and other German cities.
</item 9>

<item 10>
Philadelphia
According to the Census Bureau, the median household income in 2013 was $36,836, down 7.9 percent from 2008 when the median household income was $40,008 (in
2013 dollars). For comparison, the median household income among metropolitan areas was $60,482, down 8.2 percent in the same period, and the national median
household income was $55,250, down 7.0 percent from 2008. The city's wealth disparity is evident when neighborhoods are compared. Residents in Society Hill had
a median household income of $93,720 while residents in one of North Philadelphia's districts reported the lowest median household income, $14,185.
</item 10>

<item 11>
Household income in the United States
One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the
Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
</item 11>

<item 12>
Estonia
As a member of the European Union, Estonia is considered a high-income economy by the World Bank. The GDP (PPP) per capita of the country, a good indicator of
wealth, was in 2015 $28,781 according to the IMF, between that of Slovak Republic and Lithuania, but below that of other long-time EU members such as Italy or
Spain. The country is ranked 8th in the 2015 Index of Economic Freedom, and the 4th freest economy in Europe. Because of its rapid growth, Estonia has often
been described as a Baltic Tiger beside Lithuania and Latvia. Beginning 1 January 2011, Estonia adopted the euro and became the 17th eurozone member state.
</item 12>

<item 13>
The Blitz
Although the intensity of the bombing was not as great as prewar expectations so an equal comparison is impossible, no psychiatric crisis occurred because of
the Blitz even during the period of greatest bombing of September 1940. An American witness wrote "By every test and measure I am able to apply, these people
are staunch to the bone and won't quit ... the British are stronger and in a better position than they were at its beginning". People referred to raids as if
they were weather, stating that a day was "very blitzy".:75,261 However, another American who visited Britain, the publisher Ralph Ingersoll, wrote soon after
the Blitz eased on 15 September that:
</item 13>

<item 14>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 14>

<item 15>
Household income in the United States
Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the
mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all
households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends
to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US
Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
</item 15>

<item 16>
Ashkenazi Jews
It is estimated that in the 11th century Ashkenazi Jews composed only three percent of the world's Jewish population, while at their peak in 1931 they accounted
for 92 percent of the world's Jews. Immediately prior to the Holocaust, the number of Jews in the world stood at approximately 16.7 million. Statistical figures
vary for the contemporary demography of Ashkenazi Jews, oscillating between 10 million and 11.2 million. Sergio DellaPergola in a rough calculation of Sephardic
and Mizrahi Jews, implies that Ashkenazi make up less than 74% of Jews worldwide. Other estimates place Ashkenazi Jews as making up about 75% of Jews worldwide.
</item 16>

<item 17>
History of taxation in the United States
Congress enacted an income tax in October 1913 as part of the Revenue Act of 1913, levying a 1% tax on net personal incomes above $3,000, with a 6% surtax on
incomes above $500,000. By 1918, the top rate of the income tax was increased to 77% (on income over $1,000,000, equivalent of 15,300,000 in 2012 dollars) to
finance World War I. The average rate for the rich however, was only 15%. The top marginal tax rate was reduced to 58% in 1922, to 25% in 1925 and finally to
24% in 1929. In 1932 the top marginal tax rate was increased to 63% during the Great Depression and steadily increased, reaching 94% (on all income over
$200,000, equivalent of 2,500,000 in 2012 dollars) in 1945. During World War II, Congress introduced payroll withholding and quarterly tax payments.
</item 17>

<item 18>
Society of Communist Czechoslovakia
Czechoslovakia, of all the East European countries, entered the postwar era with a relatively balanced social structure and an equitable distribution of
resources. Despite some poverty, overall it was a country of relatively well-off workers, small-scale producers, farmers, and a substantial middle class. Nearly
half the population was in the middle-income bracket. Ironically, perhaps, it was balanced and relatively prosperous Czechoslovakia that carried nationalization
and income redistribution further than any other East European country. By the mid-1960s, the complaint was that leveling had gone too far. Earning
differentials between blue-collar and white-collar workers were lower than in any other country in Eastern Europe. Further, equitable income distribution was
combined in the late 1970s with relative prosperity. Along with East Germany and Hungary, Czechoslovakia enjoyed one of the highest standards of living of any
of the Warsaw Pact countries through the 1980s.
</item 18>

<item 19>
Economic inequality
In many countries, there is a Gender pay gap in favor of males in the labor market. Several factors other than discrimination may contribute to this gap. On
average, women are more likely than men to consider factors other than pay when looking for work, and may be less willing to travel or relocate. Thomas Sowell,
in his book Knowledge and Decisions, claims that this difference is due to women not taking jobs due to marriage or pregnancy, but income studies show that that
does not explain the entire difference. A U.S. Census's report stated that in US once other factors are accounted for there is still a difference in earnings
between women and men. The income gap in other countries ranges from 53% in Botswana to -40% in Bahrain.
</item 19>

<item 20>
Switzerland
Switzerland is one of the richest and wealthiest countries in the world. Switzerland ranks top or close to the top in several metrics of national performance,
including government transparency, civil liberties, quality of life, economic competitiveness, and human development. It has the highest nominal wealth
(financial and non-financial assets) per adult in the world according to Credit Suisse and the eighth-highest per capita gross domestic product on the IMF list.
Zürich and Geneva have each been ranked among the top cities with the highest quality of life in the world, with the former ranked 2nd globally, according to
Mercer.
</item 20>
=== END ITEM id=a63740a904734fc3 ===

=== ITEM id=61b7c17c4bb7227c ===
Gold sentences and facts:
Sentence 0: When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since 1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
  Fact 0.0: World War II started in 1939.
  Fact 0.1: World War II divided the world into two alliances, the Allies and the Axis powers.
  Fact 0.2: The Allies included the United Kingdom and France at first in Europe.
  Fact 0.3: The Allies included China in Asia since 1937.
  Fact 0.4: The Soviet Union and the United States joined the Allies in 1941.
  Fact 0.5: The Axis powers consisted of Germany, Italy and Japan.
  Fact 0.6: During World War II, the United States, United Kingdom, and Soviet Union controlled Allied policy.
  Fact 0.7: The United States, United Kingdom, and Soviet Union emerged as the Big Three.
  Fact 0.8: The Republic of China and the Big Three were referred to as a trusteeship of the powerful.
  Fact 0.9: The Republic of China and the Big Three were recognized as the Allied Big Four in the Declaration by United Nations in 1942.
  Fact 0.10: The four countries were referred to as the Four Policemen of the Allies.
  Fact 0.11: The four countries were considered the primary victors of World War II.
  Fact 0.12: The importance of France was acknowledged by its inclusion, along with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
Sentence 1: The United Nations Security Council ``veto power ''refers to the power of the permanent members of the United Nations Security Council to veto any`` substantive'' resolution. A permanent member's abstention or absence does not prevent a draft resolution from being adopted. However, the veto power does not apply to ``procedural ''votes, as determined by the permanent members themselves. A permanent member can also block the selection of a Secretary - General, although a formal veto is unnecessary since the vote is taken behind closed doors.
  Fact 1.0: The United Nations Security Council veto power refers to the power of the permanent members to veto any substantive resolution.
  Fact 1.1: A permanent member's abstention or absence does not prevent a draft resolution from being adopted.
  Fact 1.2: The veto power does not apply to procedural votes.
  Fact 1.3: Procedural votes are determined by the permanent members themselves.
  Fact 1.4: A permanent member can also block the selection of a Secretary-General.
  Fact 1.5: A formal veto is unnecessary to block the selection of a Secretary-General because the vote is taken behind closed doors.
Sentence 2: During World War II, Hayek began the ‘Abuse of Reason’ project. His goal was to show how a number of then-popular doctrines and beliefs had a common origin in some fundamental misconceptions about the social science. In his philosophy of science, which has much in common with that of his good friend Karl Popper, Hayek was highly critical of what he termed scientism: a false understanding of the methods of science that has been mistakenly forced upon the social sciences, but that is contrary to the practices of genuine science. Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification with the associationists' false view that all scientific explanations are simple two-variable linear relationships.
  Fact 2.0: During World War II, Hayek began the Abuse of Reason project.
  Fact 2.1: Hayek's goal was to show how a number of then-popular doctrines and beliefs had a common origin in some fundamental misconceptions about the social science.
  Fact 2.2: Hayek's philosophy of science has much in common with that of his good friend Karl Popper.
  Fact 2.3: Hayek was highly critical of what he termed scientism.
  Fact 2.4: Scientism is a false understanding of the methods of science that has been mistakenly forced upon the social sciences.
  Fact 2.5: Scientism is contrary to the practices of genuine science.
  Fact 2.6: Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification with the associationists' false view.
  Fact 2.7: The associationists' false view is that all scientific explanations are simple two-variable linear relationships.

Retrieved items:
<item 1>
Great power
Over time, the relative power of these five nations fluctuated, which by the dawn of the 20th century had served to create an entirely different balance of
power. Some, such as the United Kingdom and Prussia (as the founder of the newly formed German state), experienced continued economic growth and political
power. Others, such as Russia and Austria-Hungary, stagnated. At the same time, other states were emerging and expanding in power, largely through the process
of industrialization. These countries seeking to attain great power status were: Italy after the Risorgimento, Japan after the Meiji Restoration, and the United
States after its civil war. By the dawn of the 20th century, the balance of world power had changed substantially since the Congress of Vienna. The Eight-Nation
Alliance was a belligerent alliance of eight nations against the Boxer Rebellion in China. It formed in 1900 and consisted of the five Congress powers plus
Italy, Japan, and the United States, representing the great powers at the beginning of 20th century.
</item 1>

<item 2>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
</item 2>

<item 3>
Friedrich Hayek
With the help of Mises, in the late 1920s Hayek founded and served as director of the Austrian Institute for Business Cycle Research, before joining the faculty
of the London School of Economics (LSE) in 1931 at the behest of Lionel Robbins. Upon his arrival in London, Hayek was quickly recognised as one of the leading
economic theorists in the world, and his development of the economics of processes in time and the co-ordination function of prices inspired the ground-breaking
work of John Hicks, Abba Lerner, and many others in the development of modern microeconomics.
</item 3>

<item 4>
Friedrich Hayek
Hayek had made contact with many at the U. of Chicago in the 1940s, with Hayek's The Road to Serfdom playing a seminal role in transforming how Milton Friedman
and others understood how society works. Hayek conducted a number in influential faculty seminars while at the U. of Chicago, and a number of academics worked
on research projects sympathetic to some of Hayek's own, such as Aaron Director, who was active in the Chicago School in helping to fund and establish what
became the "Law and Society" program in the University of Chicago Law School. Hayek, Frank Knight, Friedman and George Stigler worked together in forming the
Mont Pèlerin Society, an international forum for libertarian economists. Hayek and Friedman cooperated in support of the Intercollegiate Society of
Individualists, later renamed the Intercollegiate Studies Institute, an American student organisation devoted to libertarian ideas.
</item 4>

<item 5>
Friedrich Hayek
Despite this comment, Samuelson spent the last 50 years of his life obsessed with the problems of capital theory identified by Hayek and Böhm-Bawerk, and
Samuelson flatly judged Hayek to have been right and his own teacher, Joseph Schumpeter, to have been wrong on the central economic question of the 20th
century, the feasibility of socialist economic planning in a production goods dominated economy.
</item 5>

<item 6>
Big Brother 19 (American season)
If a HouseGuest's veto card is found, they will be eliminated, though the owner of the veto cards will not be revealed until the end of the competition. The
HouseGuest who hides their veto card the best will win the Power of Veto. Jason was the winner. On Day 69, Jason decided not to use the Power of Veto. On Day
71, Matt broke the Have - Not rules and earned a penalty vote on eviction night. On Day 72, Matt was evicted by a 6 - 0 vote. He became the fourth member of the
jury.
</item 6>

<item 7>
United Nations Security Council
The Security Council consists of fifteen members. The great powers that were the victors of World War II -- the Soviet Union (now represented by the Russian
Federation), the United Kingdom, France, the Republic of China (now represented by the People's Republic of China), and the United States -- serve as the body's
five permanent members. These permanent members can veto any substantive Security Council resolution, including those on the admission of new member states or
candidates for Secretary - General. The Security Council also has 10 non-permanent members, elected on a regional basis to serve two - year terms. The body's
presidency rotates monthly among its members.
</item 7>

<item 8>
Southern Europe
The Nazi regime under Adolf Hitler came to power in 1933, and along with Mussolini's Italy sought to gain control of the continent by the Second World War.
Following the Allied victory in the Second World War, Europe was divided by the Iron Curtain. The countries in Southeastern Europe were dominated by the Soviet
Union and became communist states. The major non-communist Southern European countries joined a US-led military alliance (NATO) and formed the European Economic
Community amongst themselves. The countries in the Soviet sphere of influence joined the military alliance known as the Warsaw Pact and the economic bloc called
Comecon. Yugoslavia was neutal.
</item 8>

<item 9>
President of the Senate
The Vice President of the United States is assigned the responsibility of presiding over the Senate and designated as its president by the United States
Constitution. The vice president, as President of the Senate, has the authority (ex officio, for he or she is not an elected member of the Senate) to cast a tie
- breaking vote. Other than this, the rules of the Senate grant its president very little power (in contrast to the powerful office of Speaker of the House of
Representatives).
</item 9>

<item 10>
Friedrich Hayek
Hayek's work on the microeconomics of the choice theoretics of investment, non-permanent goods, potential permanent resources, and economically-adapted
permanent resources mark a central dividing point between his work in areas of macroeconomics and that of almost all other economists. Hayek's work on the
macroeconomic subjects of central planning, trade cycle theory, the division of knowledge, and entrepreneurial adaptation especially, differ greatly from the
opinions of macroeconomic "Marshallian" economists in the tradition of John Maynard Keynes and the microeconomic "Walrasian" economists in the tradition of Abba
Lerner.
</item 10>

<item 11>
Great power
China, France, Russia, the United Kingdom and the United States are often referred to as great powers by academics due to "their political and economic
dominance of the global arena". These five nations are the only states to have permanent seats with veto power on the UN Security Council. They are also the
only recognized "Nuclear Weapons States" under the Nuclear Non-Proliferation Treaty, and maintain military expenditures which are among the largest in the
world. However, there is no unanimous agreement among authorities as to the current status of these powers or what precisely defines a great power. For example,
sources have at times referred to China, France, Russia and the United Kingdom as middle powers.
</item 11>

<item 12>
Friedrich Hayek
Hayek's influence on the development of economics is widely acknowledged. Hayek is the second-most frequently cited economist (after Kenneth Arrow) in the Nobel
lectures of the prize winners in economics, which is particularly striking since his own lecture was critical of the field of orthodox economics and
neo-classical modelisation. A number of Nobel Laureates in economics, such as Vernon Smith and Herbert A. Simon, recognise Hayek as the greatest modern
economist. Another Nobel winner, Paul Samuelson, believed that Hayek was worthy of his award but nevertheless claimed that "there were good historical reasons
for fading memories of Hayek within the mainstream last half of the twentieth century economist fraternity. In 1931, Hayek's Prices and Production had enjoyed
an ultra-short Byronic success. In retrospect hindsight tells us that its mumbo-jumbo about the period of production grossly misdiagnosed the macroeconomics of
the 1927–1931 (and the 1931–2007) historical scene".
</item 12>

<item 13>
Friedrich Hayek
In 1978, Hayek came into conflict with the Liberal Party leader, David Steel, who claimed that liberty was possible only with "social justice and an equitable
distribution of wealth and power, which in turn require a degree of active government intervention" and that the Conservative Party were more concerned with the
connection between liberty and private enterprise than between liberty and democracy. Hayek claimed that a limited democracy might be better than other forms of
limited government at protecting liberty but that an unlimited democracy was worse than other forms of unlimited government because "its government loses the
power even to do what it thinks right if any group on which its majority depends thinks otherwise".
</item 13>

<item 14>
Konrad Adenauer
Konrad Hermann Joseph Adenauer (German: (ˈkɔnʁaːt ˈhɛɐ̯man ˈjoːzəf ˈaːdəˌnaʊ̯ɐ) (listen); 5 January 1876 -- 19 April 1967) was a German statesman who served as
the first Chancellor of the Federal Republic of Germany (West Germany) from 1949 to 1963. He led his country from the ruins of World War II to a productive and
prosperous nation that forged close relations with France, the United Kingdom and the United States. During his years in power West Germany achieved democracy,
stability, international respect and economic prosperity (``Wirtschaftswunder '', German for`` economic miracle''). He was the first leader of the Christian
Democratic Union (CDU), a Christian Democratic party that under his leadership became one of the most influential parties in the country.
</item 14>

<item 15>
Friedrich Hayek
With regard to a safety net, Hayek advocated "some provision for those threatened by the extremes of indigence or starvation, be if only in the interest of
those who require protection against acts of desperation on the part of the needy." As referenced in the section on "The economic calculation problem," Hayek
wrote that "there is no reason why... the state should not help to organize a comprehensive system of social insurance." Summarizing on this topic, Wapshott
writes "[Hayek] advocated mandatory universal health care and unemployment insurance, enforced, if not directly provided, by the state." Bernard Harcourt says
that "Hayek was adamant about this." In the 1973 Law, Legislation, and Liberty, Hayek wrote:
</item 15>

<item 16>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 16>

<item 17>
History of Germany (1945–1990)
The intended governing body of Germany was called the Allied Control Council. The commanders - in - chief exercised supreme authority in their respective zones
and acted in concert on questions affecting the whole country. Berlin, which lay in the Soviet (eastern) sector, was also divided into four sectors with the
Western sectors later becoming West Berlin and the Soviet sector becoming East Berlin, capital of East Germany.
</item 17>

<item 18>
Vice President of the United States
The vice president is a statutory member of the National Security Council under the National Security Act of 1947, and through the 25th Amendment is the highest
- ranking official in the presidential line of succession in the executive branch of the federal government. The executive power of both the vice president and
the president is granted under Article Two, Section One of the Constitution. The vice president is indirectly elected, together with the president, to a four -
year term of office by the people of the United States through the Electoral College. The Office of the Vice President of the United States assists and
organizes the vice president's official functions.
</item 18>

<item 19>
Friedrich Hayek
Hayek's greatest intellectual debt was to Carl Menger, who pioneered an approach to social explanation similar to that developed in Britain by Bernard
Mandeville and the Scottish moral philosophers in the Scottish Enlightenment. He had a wide-reaching influence on contemporary economics, politics, philosophy,
sociology, psychology and anthropology. For example, Hayek's discussion in The Road to Serfdom (1944) about truth, falsehood and the use of language influenced
some later opponents of postmodernism.
</item 19>

<item 20>
Great power
When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since
1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the
United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred
as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as
the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along
with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
</item 20>

<item 21>
Balance of power (international relations)
The principle involved in preserving the balance of power as a conscious goal of foreign policy, as David Hume pointed out in his Essay on the Balance of Power,
is as old as history, and was used by Greeks such as Thucydides both as political theorists and as practical statesmen.
</item 21>

<item 22>
Parliament
In the United Kingdom, Parliament consists of the House of Commons, the House of Lords, and the Monarch. The House of Commons is composed of 650 (soon to be
600) members who are directly elected by British citizens to represent single - member constituencies. The leader of a Party that wins more than half the seats,
or less than half but is able to gain the support of smaller parties to achieve a majority in the house is invited by the Monarch to form a government. The
House of Lords is a body of long - serving, unelected members: Lords Temporal - 92 of whom inherit their titles (and of whom 90 are elected internally by
members of the House to lifetime seats), 588 of whom have been appointed to lifetime seats, and Lords Spiritual - 26 bishops, who are part of the house while
they remain in office.
</item 22>

<item 23>
Saint Helena
There are fifteen seats in the Legislative Council of Saint Helena, a unicameral legislature, in addition to a Speaker and a Deputy Speaker. Twelve of the
fifteen members are elected in elections held every four years. The three ex officio members are the Chief Secretary, Financial Secretary and Attorney General.
The Executive Council is presided over by the Governor, and consists of three ex officio officers and five elected members of the Legislative Council appointed
by the Governor. There is no elected Chief Minister, and the Governor acts as the head of government. In January 2013 it was proposed that the Executive Council
would be led by a "Chief Councillor" who would be elected by the members of the Legislative Council and would nominate the other members of the Executive
Council. These proposals were put to a referendum on 23 March 2013 where they were defeated by 158 votes to 42 on a 10% turnout.
</item 23>

<item 24>
Dwight D. Eisenhower
As the 1954 congressional elections approached, and it became evident that the Republicans were in danger of losing their thin majority in both houses,
Eisenhower was among those blaming the Old Guard for the losses, and took up the charge to stop suspected efforts by the right wing to take control of the GOP.
Eisenhower then articulated his position as a moderate, progressive Republican: "I have just one purpose ... and that is to build up a strong progressive
Republican Party in this country. If the right wing wants a fight, they are going to get it ... before I end up, either this Republican Party will reflect
progressivism or I won't be with them anymore."
</item 24>

<item 25>
Dwight D. Eisenhower
Whittaker was unsuited for the role and soon retired. Stewart and Harlan were conservative Republicans, while Brennan was a Democrat who became a leading voice
for liberalism. In selecting a Chief Justice, Eisenhower looked for an experienced jurist who could appeal to liberals in the party as well as law-and-order
conservatives, noting privately that Warren "represents the kind of political, economic, and social thinking that I believe we need on the Supreme Court ... He
has a national name for integrity, uprightness, and courage that, again, I believe we need on the Court". In the next few years Warren led the Court in a series
of liberal decisions that revolutionized the role of the Court.
</item 25>

<item 26>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 26>

<item 27>
Dwight D. Eisenhower
Two controversies during the campaign tested him and his staff, but did not affect the campaign. One involved a report that Nixon had improperly received funds
from a secret trust. Nixon spoke out adroitly to avoid potential damage, but the matter permanently alienated the two candidates. The second issue centered on
Eisenhower's relented decision to confront the controversial methods of Joseph McCarthy on his home turf in a Wisconsin appearance. Just two weeks prior to the
election, Eisenhower vowed to go to Korea and end the war there. He promised to maintain a strong commitment against Communism while avoiding the topic of NATO;
finally, he stressed a corruption-free, frugal administration at home.
</item 27>

<item 28>
Friedrich Hayek
During World War II, Hayek began the ‘Abuse of Reason’ project. His goal was to show how a number of then-popular doctrines and beliefs had a common origin in
some fundamental misconceptions about the social science. In his philosophy of science, which has much in common with that of his good friend Karl Popper, Hayek
was highly critical of what he termed scientism: a false understanding of the methods of science that has been mistakenly forced upon the social sciences, but
that is contrary to the practices of genuine science. Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification
with the associationists' false view that all scientific explanations are simple two-variable linear relationships.
</item 28>

<item 29>
Warsaw Pact
The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces
controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw
Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the
Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of
the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
</item 29>

<item 30>
Friedrich Hayek
At the University of Vienna, Hayek earned doctorates in law and political science in 1921 and 1923 respectively; and he also studied philosophy, psychology, and
economics. For a short time, when the University of Vienna closed, Hayek studied in Constantin von Monakow's Institute of Brain Anatomy, where Hayek spent much
of his time staining brain cells. Hayek's time in Monakow's lab, and his deep interest in the work of Ernst Mach, inspired Hayek's first intellectual project,
eventually published as The Sensory Order (1952). It located connective learning at the physical and neurological levels, rejecting the "sense data"
associationism of the empiricists and logical positivists. Hayek presented his work to the private seminar he had created with Herbert Furth called the
Geistkreis.
</item 30>

<item 31>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 31>

<item 32>
Friedrich Hayek
Friedrich Hayek CH (German: [ˈfʁiːdʁɪç ˈaʊ̯ɡʊst ˈhaɪ̯ɛk]; 8 May 1899 – 23 March 1992), born in Austria-Hungary as Friedrich August von Hayek and frequently
referred to as F. A. Hayek, was an Austrian and British economist and philosopher best known for his defense of classical liberalism. Hayek shared the 1974
Nobel Memorial Prize in Economic Sciences with Gunnar Myrdal for his "pioneering work in the theory of money and economic fluctuations and ... penetrating
analysis of the interdependence of economic, social and institutional phenomena."
</item 32>

<item 33>
Powers of the United States Congress
In 1993, one writer noted ``Congress's war power has become the most flagrantly disregarded provision in the Constitution, ''and that the`` real erosion (of
Congressional authority to declare war) began after World War II.'' President George H.W. Bush claimed he could begin Operation Desert Storm and launch a
``deliberate, unhurried, post -- Cold War decision to start a war ''without Congressional approval. Critics charge that President George W. Bush largely
initiated the Iraq War with little debate in Congress or consultation with Congress, despite a Congressional vote on military force authorization. Disagreement
about the extent of congressional versus presidential power regarding war has been present periodically throughout the nation's history.
</item 33>

<item 34>
Friedrich Hayek
For Hayek, the supposedly stark difference between authoritarianism and totalitarianism has much importance and Hayek places heavy weight on this distinction in
his defence of transitional dictatorship. For example, when Hayek visited Venezuela in May 1981, he was asked to comment on the prevalence of totalitarian
regimes in Latin America. In reply, Hayek warned against confusing "totalitarianism with authoritarianism," and said that he was unaware of "any totalitarian
governments in Latin America. The only one was Chile under Allende". For Hayek, however, the word 'totalitarian' signifies something very specific: the want to
“organize the whole of society” to attain a “definite social goal” —which is stark in contrast to “liberalism and individualism”.
</item 34>

<item 35>
Article One of the United States Constitution
Supreme Court has often reaffirmed Congress's exclusive hold on this power (e.g. Burns v. Wilson, 346 U.S. 137 (1953)). Congress used this power twice soon
after World War II with the enactment of two statutes: the Uniform Code of Military Justice to improve the quality and fairness of courts martial and military
justice, and the Federal Tort Claims Act which among other rights had allowed military service persons to sue for damages until the U.S. Supreme Court repealed
that section of the statute in a divisive series of cases, known collectively as the Feres Doctrine.
</item 35>

<item 36>
Friedrich Hayek
On his mother's side, Hayek was second cousin to the philosopher Ludwig Wittgenstein. His mother often played with Wittgenstein's sisters, and had known Ludwig
well. As a result of their family relationship, Hayek became one of the first to read Wittgenstein's Tractatus Logico-Philosophicus when the book was published
in its original German edition in 1921. Although Hayek met Wittgenstein on only a few occasions, Hayek said that Wittgenstein's philosophy and methods of
analysis had a profound influence on his own life and thought. In his later years, Hayek recalled a discussion of philosophy with Wittgenstein, when both were
officers during World War I. After Wittgenstein's death, Hayek had intended to write a biography of Wittgenstein and worked on collecting family materials; and
he later assisted biographers of Wittgenstein.
</item 36>

<item 37>
Primus inter pares
Various modern figures such as the Chair of the Federal Reserve, the prime minister of parliamentary regimes, the Federal President of Switzerland, the Chief
Justice of the United States, the Archbishop of Canterbury of the Anglican Communion and the Ecumenical Patriarch of the Eastern Orthodox Church fall under both
senses: bearing higher status and various additional powers while remaining still merely equal to their peers in important senses.
</item 37>

<item 38>
Allies of World War II
The Allies of World War II, called the United Nations from the 1 January 1942 declaration, were the countries that together opposed the Axis powers during the
Second World War (1939 -- 1945). The Allies promoted the alliance as seeking to stop German, Japanese and Italian aggression.
</item 38>

<item 39>
Friedrich Hayek
During Hayek's years at the University of Vienna, Carl Menger's work on the explanatory strategy of social science and Friedrich von Wieser's commanding
presence in the classroom left a lasting influence on him. Upon the completion of his examinations, Hayek was hired by Ludwig von Mises on the recommendation of
Wieser as a specialist for the Austrian government working on the legal and economic details of the Treaty of Saint Germain. Between 1923 and 1924 Hayek worked
as a research assistant to Prof. Jeremiah Jenks of New York University, compiling macroeconomic data on the American economy and the operations of the US
Federal Reserve.
</item 39>

<item 40>
Kellogg–Briand Pact
The Kellogg–Briand Pact (or Pact of Paris, officially General Treaty for Renunciation of War as an Instrument of National Policy) is a 1928 international
agreement in which signatory states promised not to use war to resolve "disputes or conflicts of whatever nature or of whatever origin they may be, which may
arise among them". Parties failing to abide by this promise "should be denied of the benefits furnished by [the] treaty". It was signed by Germany, France, and
the United States on 27 August 1928, and by most other states soon after. Sponsored by France and the U.S., the Pact renounced the use of war and calls for the
peaceful settlement of disputes. Similar provisions were incorporated into the Charter of the United Nations and other treaties and it became a stepping-stone
to a more activist American policy. It is named after its authors, United States Secretary of State Frank B. Kellogg and French foreign minister Aristide
Briand. The pact was concluded outside the League of Nations and remains in effect.
</item 40>

<item 41>
Potsdam Conference
The Potsdam Conference (German: Potsdamer Konferenz) was held at Cecilienhof, the home of Crown Prince Wilhelm, in Potsdam, occupied Germany, from 17 July to 2
August 1945. (In some older documents it is also referred to as the Berlin Conference of the Three Heads of Government of the USSR, USA and UK.) Participants
were the Soviet Union, the United Kingdom, and the United States. The three powers were represented by Communist Party General Secretary Joseph Stalin, Prime
Ministers Winston Churchill and, later, Clement Attlee, and President Harry S. Truman.
</item 41>

<item 42>
Dwight D. Eisenhower
The Germans launched a surprise counter offensive, in the Battle of the Bulge in December 1944, which the Allies turned back in early 1945 after Eisenhower
repositioned his armies and improved weather allowed the Air Force to engage. German defenses continued to deteriorate on both the eastern front with the
Soviets and the western front with the Allies. The British wanted Berlin, but Eisenhower decided it would be a military mistake for him to attack Berlin, and
said orders to that effect would have to be explicit. The British backed down, but then wanted Eisenhower to move into Czechoslovakia for political reasons.
Washington refused to support Churchill's plan to use Eisenhower's army for political maneuvers against Moscow. The actual division of Germany followed the
lines that Roosevelt, Churchill and Stalin had previously agreed upon. The Soviet Red Army captured Berlin in a very large-scale bloody battle, and the Germans
finally surrendered on May 7, 1945.
</item 42>

<item 43>
German revolutions of 1848–49
In 1848, Austria was the predominant German state. It was considered the successor to the Holy Roman Empire, which had been dissolved by Napoleon in 1806, and
was not resurrected by the Congress of Vienna in 1815.  German Austrian chancellor Klemens von Metternich had dominated Austrian politics from 1815 until 1848.
</item 43>

<item 44>
Great power
The victorious great powers also gained an acknowledgement of their status through permanent seats at the League of Nations Council, where they acted as a type
of executive body directing the Assembly of the League. However, the Council began with only four permanent members—the United Kingdom, France, Italy, and
Japan—because the United States, meant to be the fifth permanent member, left because the US Senate voted on 19 March 1920 against the ratification of the
Treaty of Versailles, thus preventing American participation in the League.
</item 44>

<item 45>
Friedrich Hayek
Hayek's principal investigations in economics concerned capital, money, and the business cycle. Mises had earlier applied the concept of marginal utility to the
value of money in his Theory of Money and Credit (1912), in which he also proposed an explanation for "industrial fluctuations" based on the ideas of the old
British Currency School and of Swedish economist Knut Wicksell. Hayek used this body of work as a starting point for his own interpretation of the business
cycle, elaborating what later became known as the "Austrian Theory of the Business Cycle". Hayek spelled out the Austrian approach in more detail in his book,
published in 1929, an English translation of which appeared in 1933 as Monetary Theory and the Trade Cycle. There he argued for a monetary approach to the
origins of the cycle. In his Prices and Production (1931), Hayek argued that the business cycle resulted from the central bank's inflationary credit expansion
and its transmission over time, leading to a capital misallocation caused by the artificially low interest rates. Hayek claimed that "the past instability of
the market economy is the consequence of the exclusion of the most important regulator of the market mechanism, money, from itself being regulated by the market
process".
</item 45>

<item 46>
United Nations Security Council veto power
The United Nations Security Council ``veto power ''refers to the power of the permanent members of the United Nations Security Council to veto any``
substantive'' resolution. A permanent member's abstention or absence does not prevent a draft resolution from being adopted. However, the veto power does not
apply to ``procedural ''votes, as determined by the permanent members themselves. A permanent member can also block the selection of a Secretary - General,
although a formal veto is unnecessary since the vote is taken behind closed doors.
</item 46>

<item 47>
History of Germany (1945–1990)
The Cold War divided Germany between the Allies in the west and Soviets in the east. Germans had little voice in government until 1949 when two states emerged:
</item 47>

<item 48>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 48>

<item 49>
Friedrich Hayek
From 1962 until his retirement in 1968, he was a professor at the University of Freiburg, West Germany, where he began work on his next book, Law, Legislation
and Liberty. Hayek regarded his years at Freiburg as "very fruitful". Following his retirement, Hayek spent a year as a visiting professor of philosophy at the
University of California, Los Angeles, where he continued work on Law, Legislation and Liberty, teaching a graduate seminar by the same name and another on the
philosophy of social science. Primary drafts of the book were completed by 1970, but Hayek chose to rework his drafts and finally brought the book to
publication in three volumes in 1973, 1976 and 1979.
</item 49>

<item 50>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 50>
=== END ITEM id=61b7c17c4bb7227c ===
