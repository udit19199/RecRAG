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

This file has 1 items.

=== ITEM id=d41657f38a373a4b ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.1: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.2: Ibn Saud united the four regions into a single state.
  Fact 0.3: Ibn Saud united the regions through a series of conquests beginning in 1902.
  Fact 0.4: The first of these conquests, in 1902, was the capture of Riyadh.
  Fact 0.5: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 0.6: Saudi Arabia has since been an absolute monarchy.
  Fact 0.7: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.8: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 0.9: The global spread of the Wahhabi movement is largely financed by the oil and gas trade.
  Fact 0.10: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 0.11: This name refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 0.12: Al-Masjid al-Haram and Al-Masjid an-Nabawi are the two holiest places in Islam.
  Fact 0.13: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 0.14: As of 2013, 20 million of the population were Saudi nationals.
  Fact 0.15: As of 2013, 8 million of the population were foreigners.
  Fact 0.16: As of 2017, the population is 33 million.
  Fact 0.17: The state's official language is Arabic.
Sentence 1: Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
  Fact 1.0: The term 'Near East' fell into disgrace in diplomatic and military circles.
  Fact 1.1: The term 'Middle East' subsequently prevailed.
  Fact 1.2: 'Near East' continues in some circles at the discretion of the defining agency or academic department.
  Fact 1.3: The Near East and the Middle East are not generally considered distinct regions as they were at their original definition.
Sentence 2: Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.  The most common desalination processes are distillation and reverse osmosis.  Desalination is currently expensive compared to most alternative sources of water, and only a very small fraction of total human use is satisfied by desalination. It is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas. However, there is growth in desalination for agricultural use, and highly populated areas such as Singapore or California. The most extensive use is in the Persian Gulf.
  Fact 2.0: Desalination is an artificial process converting saline water (generally sea water) to fresh water.
  Fact 2.1: The most common desalination processes are distillation and reverse osmosis.
  Fact 2.2: Desalination is currently expensive compared to most alternative sources of water.
  Fact 2.3: Only a very small fraction of total human use is satisfied by desalination.
  Fact 2.4: Desalination is usually only economically practical for high-valued uses, such as household and industrial uses, in arid areas.
  Fact 2.5: There is growth in desalination for agricultural use.
  Fact 2.6: There is growth in desalination for highly populated areas such as Singapore or California.
  Fact 2.7: The most extensive use of desalination is in the Persian Gulf.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 3.3: The Kingdom of Saudi Arabia is north of Yemen.
  Fact 3.4: Saudi Arabia has extensive coastlines on the Persian Gulf and Red Sea.
  Fact 3.5: These coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 3.6: Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 3.7: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.8: The exact size of Saudi Arabia remains unknown because of the undefined boundaries.
  Fact 3.9: The Republic of Yemen was formerly two separate countries.
  Fact 3.10: The two former countries were the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.11: The Saudi government estimates the country's area at 2,217,949 square kilometres.
  Fact 3.12: Other reputable estimates of the country's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 3.13: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 3.14: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas.
  Fact 3.15: In the early 1990s, population distribution varied greatly among the densely populated interior oases.
  Fact 3.16: In the early 1990s, population distribution varied greatly among the vast, almost empty deserts.

Retrieved items:
<item 1>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 1>

<item 2>
Ancient Egyptian agriculture
The civilization of Ancient Egypt was indebted to the Nile River and its dependable seasonal flooding. The river's predictability and the fertile soil allowed
the Egyptians to build an empire on the basis of great agricultural wealth. Egyptians are credited as being one of the first groups of people to practice
agriculture on a large scale. This was possible because of the ingenuity of the Egyptians as they developed basin irrigation. Their farming practices allowed
them to grow staple food crops, especially grains such as wheat and barley, and industrial crops, such as flax and papyrus.
</item 2>

<item 3>
Cotton
Since cotton is somewhat salt and drought tolerant, this makes it an attractive crop for arid and semiarid regions. As water resources get tighter around the
world, economies that rely on it face difficulties and conflict, as well as potential environmental problems. For example, improper cropping and irrigation
practices have led to desertification in areas of Uzbekistan, where cotton is a major export. In the days of the Soviet Union, the Aral Sea was tapped for
agricultural irrigation, largely of cotton, and now salination is widespread.
</item 3>

<item 4>
Deuteronilus Mensae
Deuteronilus Mensae is a region on Mars 937 km across and centered at . It covers 344°–325° West and 40°–48° North. Deuteronilus region lies just to the north
of Arabia Terra and is included in the Ismenius Lacus quadrangle. It is along the dichotomy boundary, that is between the old, heavily cratered southern
highlands and the low plains of the northern hemisphere. The region contains flat-topped knobby terrain that may have been formed by glaciers at some time in
the past. Deuteronilus Mensae is to the immediate west of Protonilus Mensae and Ismeniae Fossae. Glaciers persist in the region in modern times, with at least
one glacier estimated to have formed as recently as 100,000 to 10,000 years ago. Recent evidence from the radar on the Mars Reconnaissance Orbiter has shown
that parts of Deuteronilus Mensae do indeed contain ice.
</item 4>

<item 5>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 5>

<item 6>
Shoalhaven Scheme
The Shoalhaven Scheme is a dual-purpose water supply and hydro-electric power generation scheme located on the South Coast region of New South Wales, Australia.
</item 6>

<item 7>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 7>

<item 8>
Karakum Desert
The desert is crossed by the second largest irrigation canal in the world, the Karakum Canal, which brings water from the Amu Darya to southern regions of the
desert. Construction on the canal was started in 1954 and completed in 1958. It is 1,375 km in length, and carries 13-20 km³ of water annually. Leakages from
the canal have created lakes and ponds along the canal and the rise in groundwater has caused widespread soil salination.
</item 8>

<item 9>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 9>

<item 10>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 10>

<item 11>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 11>

<item 12>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 12>

<item 13>
Water supply and sanitation in South Africa
Total annual water withdrawal was estimated at 12.5 km3 in 2000, of which about 17% was for municipal water use. In the northern parts of the country, both
surface water and groundwater resources are nearly fully developed and utilised. In the well - watered southeastern regions of the country significant
undeveloped and little - used resources exist. The Gauteng area around Johannesburg, which is very water scarce, receives water from various dams in the area
such as the Vaal Dam and imports water from the Orange River system through the Lesotho Highlands Water Project, in particular from the Katse Dam. Cape Town
receives its drinking water from an extensive system of rivers and dams, including the Berg River Dam.
</item 13>

<item 14>
Lake Manzala
Lake Manzala ( "baḥīrat manzala"), also Manzaleh, is a brackish lake, sometimes called a lagoon, in northeastern Egypt on the Nile Delta near Port Said and a
few miles from the ancient ruins at Tanis. It is the largest of the northern deltaic lakes of Egypt. As of 2008 it is 47 km long and 30 km wide.
</item 14>

<item 15>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 15>

<item 16>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 16>

<item 17>
Water resources
Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.  The most common desalination processes are
distillation and reverse osmosis.  Desalination is currently expensive compared to most alternative sources of water, and only a very small fraction of total
human use is satisfied by desalination. It is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas.
However, there is growth in desalination for agricultural use, and highly populated areas such as Singapore or California. The most extensive use is in the
Persian Gulf.
</item 17>

<item 18>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 18>

<item 19>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 19>

<item 20>
Chott Melrhir
Chott Melrhir () also known as Chott Melghir or Chott Melhir is an endorheic salt lake in northeastern Algeria. It the westernmost part of a series of
depressions, which extend from the Gulf of Gabès into the Sahara. They were created between Miocene and Early Pleistocene as a result of compression
accompanying the formation of the Atlas Mountains. With the maximum area of about , Chott Melrhir is the largest lake in Algeria. It lies almost entirely below
the sea level and contains the lowest point in Algeria, . Its size varies over the year and is usually larger than from east to west. The nearby cities are
Biskra (60 km north-east), El Oued and Touggourt (85 km south).
</item 20>
=== END ITEM id=d41657f38a373a4b ===
