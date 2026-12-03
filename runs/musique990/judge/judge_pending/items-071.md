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

=== ITEM id=da0c73e9465e6ede ===
Gold sentences and facts:
Sentence 0: Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
  Fact 0.0: Subsequently, with the disgrace of 'Near East' in diplomatic and military circles, 'Middle East' prevailed.
  Fact 0.1: 'Near East' continues in some circles at the discretion of the defining agency or academic department.
  Fact 0.2: The Near East and the Middle East are not generally considered distinct regions as they were at their original definition.
Sentence 1: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 1.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 1.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 1.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 1.3: The Kingdom of Saudi Arabia is north of Yemen.
  Fact 1.4: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 1.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 1.6: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 1.7: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 1.8: Because the boundaries are undefined, the exact size of Saudi Arabia remains unknown.
  Fact 1.9: The Saudi government estimates the country's area at 2,217,949 square kilometres.
  Fact 1.10: Other reputable estimates of the country's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 1.11: Less than 1% of the total area of Saudi Arabia is suitable for cultivation.
  Fact 1.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 2: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 2.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 2.1: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 2.2: Ibn Saud united the four regions into a single state through a series of conquests.
  Fact 2.3: Ibn Saud's conquests began in 1902 with the capture of Riyadh.
  Fact 2.4: Riyadh was the ancestral home of the House of Saud.
  Fact 2.5: Saudi Arabia has since been an absolute monarchy.
  Fact 2.6: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 2.7: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 2.8: The global spread of the Wahhabi movement is largely financed by the oil and gas trade.
  Fact 2.9: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 2.10: This name refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 2.11: Mecca and Medina are the two holiest places in Islam.
  Fact 2.12: As of 2013, the state of Saudi Arabia had a total population of 28.7 million.
  Fact 2.13: As of 2013, 20 million of the population were Saudi nationals.
  Fact 2.14: As of 2013, 8 million of the population were foreigners.
  Fact 2.15: As of 2017, the population of Saudi Arabia is 33 million.
  Fact 2.16: The official language of Saudi Arabia is Arabic.
Sentence 3: A shamal (, 'north') is a northwesterly wind blowing over Iraq and the Persian Gulf states (including Saudi Arabia and Kuwait), often strong during the day, but decreasing at night. This weather effect occurs anywhere from once to several times a year, mostly in summer but sometimes in winter. The resulting wind typically creates large sandstorms that impact Iraq, most sand having been picked up from Jordan and Syria.
  Fact 3.0: A shamal ('north') is a northwesterly wind.
  Fact 3.1: The shamal blows over Iraq and the Persian Gulf states, including Saudi Arabia and Kuwait.
  Fact 3.2: The shamal is often strong during the day but decreases at night.
  Fact 3.3: The shamal occurs anywhere from once to several times a year.
  Fact 3.4: The shamal mostly occurs in summer but sometimes in winter.
  Fact 3.5: The shamal typically creates large sandstorms that impact Iraq.
  Fact 3.6: Most of the sand in these sandstorms has been picked up from Jordan and Syria.

Retrieved items:
<item 1>
Shilveh-ye Olya
Shilveh-ye Olya (, also Romanized as Shīlveh-ye ‘Olyā; also known as Shelveh-ye ‘Olyā and Shīlveh-ye Bālā) is a village in Ojarud-e Sharqi Rural District, Muran
District, Germi County, Ardabil Province, Iran. At the 2006 census, its population was 268, in 52 families.
</item 1>

<item 2>
Alexandria Bucephalous
Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the
Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus
had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards,
suggesting it was intended as a center of commerce.
</item 2>

<item 3>
Geography of Saudi Arabia
The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen.
Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The
kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly
two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size
of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and
2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the
towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
</item 3>

<item 4>
Umayyad Caliphate
The Diwan of Umar, assigning annuities to all Arabs and to the Muslim soldiers of other races, underwent a change in the hands of the Umayyads. The Umayyads
meddled with the register and the recipients regarded pensions as the subsistence allowance even without being in active service. Hisham reformed it and paid
only to those who participated in battle. On the pattern of the Byzantine system the Umayyads reformed their army organization in general and divided it into
five corps: the centre, two wings, vanguards and rearguards, following the same formation while on march or on a battle field. Marwan II (740–50) abandoned the
old division and introduced Kurdus (cohort), a small compact body. The Umayyad troops were divided into three divisions: infantry, cavalry and artillery. Arab
troops were dressed and armed in Greek fashion. The Umayyad cavalry used plain and round saddles. The artillery used arradah (ballista), manjaniq (the mangonel)
and dabbabah or kabsh (the battering ram).
</item 4>

<item 5>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 5>

<item 6>
Umayyad Caliphate
Ali was assassinated in 661 by a Kharijite partisan. Six months later in the same year, in the interest of peace, Hasan ibn Ali, highly regarded for his wisdom
and as a peacemaker, and the Second Imam for the Shias, and the grandson of Muhammad, made a peace treaty with Muawiyah I. In the Hasan-Muawiya treaty, Hasan
ibn Ali handed over power to Muawiya on the condition that he be just to the people and keep them safe and secure, and after his death he not establish a
dynasty. This brought to an end the era of the Rightly Guided Caliphs for the Sunnis, and Hasan ibn Ali was also the last Imam for the Shias to be a Caliph.
Following this, Mu'awiyah broke the conditions of the agreement and began the Umayyad dynasty, with its capital in Damascus.
</item 6>

<item 7>
Umayyad Caliphate
Uthman also consolidated Muawiyah's governorship of Syria by granting him control over a larger area and appointed his foster brother Abdullah ibn Saad as the
Governor of Egypt. However, since Uthman never named an heir, he cannot be considered the founder of a dynasty.
</item 7>

<item 8>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 8>

<item 9>
Shiraz
Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of
Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from
Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed
through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing
trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus
fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has
a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
</item 9>

<item 10>
Geology
Some modern scholars, such as Fielding H. Garrison, are of the opinion that the origin of the science of geology can be traced to Persia after the Muslim
conquests had come to an end. Abu al-Rayhan al-Biruni (973–1048 CE) was one of the earliest Persian geologists, whose works included the earliest writings on
the geology of India, hypothesizing that the Indian subcontinent was once a sea. Drawing from Greek and Indian scientific literature that were not destroyed by
the Muslim conquests, the Persian scholar Ibn Sina (Avicenna, 981–1037) proposed detailed explanations for the formation of mountains, the origin of
earthquakes, and other topics central to modern geology, which provided an essential foundation for the later development of the science. In China, the polymath
Shen Kuo (1031–1095) formulated a hypothesis for the process of land formation: based on his observation of fossil animal shells in a geological stratum in a
mountain hundreds of miles from the ocean, he inferred that the land was formed by erosion of the mountains and by deposition of silt.
</item 10>

<item 11>
Near East
The U.S. Agency for International Development (USAID), an independent agency under the Department of State established in place of the Marshall Plan for the
purpose of determining and distributing foreign aid, does not use the term Near East. Its definition of Middle East corresponds to that of the State Department,
which officially prefers the term Near East.
</item 11>

<item 12>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 12>

<item 13>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 13>

<item 14>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 14>

<item 15>
Greeks
Notable Greek seafarers include people such as Pytheas of Marseilles, Scylax of Caryanda who sailed to Iberia and beyond, Nearchus, the 6th century merchant and
later monk Cosmas Indicopleustes (Cosmas who sailed to India) and the explorer of the Northwestern passage Juan de Fuca. In later times, the Romioi plied the
sea-lanes of the Mediterranean and controlled trade until an embargo imposed by the Roman Emperor on trade with the Caliphate opened the door for the later
Italian pre-eminence in trade.
</item 15>

<item 16>
Ami'oz
Ami'oz () is a moshav in southern Israel. Located in the Hevel Eshkol area of the north-western Negev desert near the border with the Gaza Strip, it falls under
the jurisdiction of Eshkol Regional Council. In it had a population of .
</item 16>

<item 17>
Umayyad Caliphate
Following this battle, Ali fought a battle against Muawiyah, known as the Battle of Siffin. The battle was stopped before either side had achieved victory, and
the two parties agreed to arbitrate their dispute. After the battle Amr ibn al-As was appointed by Muawiyah as an arbitrator, and Ali appointed Abu Musa
Ashaari. Seven months later, in February 658, the two arbitrators met at Adhruh, about 10 miles north west of Maan in Jordon. Amr ibn al-As convinced Abu Musa
Ashaari that both Ali and Muawiyah should step down and a new Caliph be elected. Ali and his supporters were stunned by the decision which had lowered the
Caliph to the status of the rebellious Muawiyah I. Ali was therefore outwitted by Muawiyah and Amr. Ali refused to accept the verdict and found himself
technically in breach of his pledge to abide by the arbitration. This put Ali in a weak position even amongst his own supporters.
</item 17>

<item 18>
Siege of Germanicia
The Siege of Germanicia or Marash was led by Muslim forces of the Rashidun Caliphate during their campaigns in Anatolia in 638. The city surrendered without
much bloodshed. This expedition is important because it marks the end of the military career of the legendary Arab Muslim general Khalid ibn Walid, who was
dismissed from the army a few months after his return from the expedition.
</item 18>

<item 19>
Ottoman Empire
The Ottoman Empire (/ˈɒtəmən/; Ottoman Turkish: دَوْلَتِ عَلِيّهٔ عُثمَانِیّه‎ Devlet-i Aliyye-i Osmâniyye, Modern Turkish: Osmanlı İmparatorluğu or Osmanlı
Devleti), also known as the Turkish Empire, Ottoman Turkey or Turkey, was an empire founded in 1299 by Oghuz Turks under Osman I in northwestern Anatolia. After
conquests in the Balkans by Murad I between 1362 and 1389, the Ottoman sultanate was transformed into a transcontinental empire and claimant to the caliphate.
The Ottomans ended the Byzantine Empire with the 1453 conquest of Constantinople by Mehmed the Conqueror.
</item 19>

<item 20>
Hellenistic period
Modern interpretations see this period as a civil war between Hellenized and orthodox forms of Judaism. Out of this revolt was formed an independent Jewish
kingdom known as the Hasmonaean Dynasty, which lasted from 165 BCE to 63 BCE. The Hasmonean Dynasty eventually disintegrated in a civil war, which coincided
with civil wars in Rome. The last Hasmonean ruler, Antigonus II Mattathias, was captured by Herod and executed in 37 BCE. In spite of originally being a revolt
against Greek overlordship, the Hasmonean kingdom and also the Herodian kingdom which followed gradually became more and more hellenized. From 37 BCE to 6 CE,
the Herodian dynasty, Jewish-Roman client kings, ruled Judea. Herod the Great considerably enlarged the Temple (see Herod's Temple), making it one of the
largest religious structures in the world. The style of the enlarged temple and other Herodian architecture shows significant Hellenistic architectural
influence.
</item 20>

<item 21>
Portugal
The land within the borders of current Portugal has been continuously settled and fought over since prehistoric times. The Celts and the Romans were followed by
the Visigothic and the Suebi Germanic peoples, who were themselves later invaded by the Moors. These Muslim peoples were eventually expelled during the
Christian Reconquista of the peninsula. By 1139, Portugal had established itself as a kingdom independent from León. In the 15th and 16th centuries, as the
result of pioneering the Age of Discovery, Portugal expanded Western influence and established the first global empire, becoming one of the world's major
economic, political and military powers.
</item 21>

<item 22>
Saudi Arabia
The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia
('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in
1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary
dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of
Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in
reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total
population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners.
</item 22>

<item 23>
Israel
The following day, the armies of four Arab countries—Egypt, Syria, Transjordan and Iraq—entered what had been British Mandatory Palestine, launching the 1948
Arab–Israeli War; Contingents from Yemen, Morocco, Saudi Arabia and Sudan joined the war. The apparent purpose of the invasion was to prevent the establishment
of the Jewish state at inception, and some Arab leaders talked about driving the Jews into the sea. According to Benny Morris, Jews felt that the invading Arab
armies aimed to slaughter the Jews. The Arab league stated that the invasion was to restore law and order and to prevent further bloodshed.
</item 23>

<item 24>
1973 oil crisis
On October 6, 1973, Syria and Egypt, with support from other Arab nations, launched a surprise attack on Israel, on Yom Kippur. This renewal of hostilities in
the Arab–Israeli conflict released the underlying economic pressure on oil prices. At the time, Iran was the world's second-largest oil exporter and a close US
ally. Weeks later, the Shah of Iran said in an interview: "Of course [the price of oil] is going to rise... Certainly! And how!... You've [Western nations]
increased the price of the wheat you sell us by 300 percent, and the same for sugar and cement... You buy our crude oil and sell it back to us, refined as
petrochemicals, at a hundred times the price you've paid us... It's only fair that, from now on, you should pay more for oil. Let's say ten times more."
</item 24>

<item 25>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 25>

<item 26>
Egypt
Although Egypt was a majority Christian country before the 7th Century, after Islam arrived, the country was slowly Islamified to become a majority Muslim
country. Egypt emerged as a centre of politics and culture in the Muslim world. Under Anwar Sadat, Islam became the official state religion and Sharia the main
source of law. It is estimated that 15 million Egyptians follow Native Sufi orders, with the Sufi leadership asserting that the numbers are much greater as many
Egyptian Sufis are not officially registered with a Sufi order.
</item 26>

<item 27>
Banu Amela
They trace their genealogy back to Amela bin Saba'a bin Yashjeb bin Ya'arib bin Qahtan who left Yemen after the fourth destruction of the Marib Dam around 200
B.C. They dwelled in Jordan and Syria settling the southern highlands and eastern valley of modern Lebanon.
</item 27>

<item 28>
Hellenistic period
The Hellenistic period covers the period of ancient Greek (Hellenic) history and Mediterranean history between the death of Alexander the Great in 323 BC and
the emergence of the Roman Empire as signified by the Battle of Actium in 31 BC and the subsequent conquest of Ptolemaic Egypt the following year. At this time,
Greek cultural influence and power was at its peak in Europe, Africa and Asia, experiencing prosperity and progress in the arts, exploration, literature,
theatre, architecture, music, mathematics, philosophy, and science. For example, competitive public games took place, ideas in biology, and popular
entertainment in theaters. It is often considered a period of transition, sometimes even of decadence or degeneration, compared to the enlightenment of the
Greek Classical era. The Hellenistic period saw the rise of New Comedy, Alexandrian poetry, the Septuagint and the philosophies of Stoicism and Epicureanism.
Greek Science was advanced by the works of the mathematician Euclid and the polymath Archimedes. The religious sphere expanded to include new gods such as the
Greco-Egyptian Serapis, eastern deities such as Attis and Cybele and the Greek adoption of Buddhism.
</item 28>

<item 29>
Geography of Pakistan
Pakistan is bordered by India to the east, Afghanistan to the west and Iran to the southwest while China borders the country in the northeast. The nation is
geopolitically placed within some of the most controversial regional boundaries which share disputes and have many - a-times escalated military tensions between
the nations, e.g., that of Kashmir with India and the Durand Line with Afghanistan. Its western borders include the Khyber Pass and Bolan Pass that have served
as traditional migration routes between Central Eurasia and South Asia.
</item 29>

<item 30>
Shaker Mahmoud
Shaker Mahmoud Hamza (born 5 May 1960) is an Iraqi football midfielder who played for Iraq in the 1986 FIFA World Cup. He also played for Al-Shabab.
</item 30>

<item 31>
Spice trade
The first country to attempt to circumnavigate Africa was Portugal, which had, since the early 15th century, begun to explore northern Africa under Henry the
Navigator. Emboldened by these early successes and eyeing a lucrative monopoly on a possible sea route to the Indies the Portuguese first crossed the Cape of
Good Hope in 1488 on an expedition led by Bartolomeu Dias. Just nine years later in 1497 on the orders of Manuel I of Portugal, four vessels under the command
of navigator Vasco da Gama rounded the Cape of Good Hope, continuing to the eastern coast of Africa to Malindi to sail across the Indian Ocean to Calicut, on
the Malabar Coast. in south India -- the capital of the local Zamorin rulers. The wealth of the Indies was now open for the Europeans to explore; the Portuguese
Empire was the earliest European seaborne empire to grow from the spice trade.
</item 31>

<item 32>
Umm al Kilab
Umm al Kilab is a settlement in Qatar, located in the municipality of Ash Shamal. Owing to its propensity for vegetation, various farms are based in the area.
</item 32>

<item 33>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 33>

<item 34>
Umayyad Caliphate
Around 746, Abu Muslim assumed leadership of the Hashimiyya in Khurasan. In 747, he successfully initiated an open revolt against Umayyad rule, which was
carried out under the sign of the black flag. He soon established control of Khurasan, expelling its Umayyad governor, Nasr ibn Sayyar, and dispatched an army
westwards. Kufa fell to the Hashimiyya in 749, the last Umayyad stronghold in Iraq, Wasit, was placed under siege, and in November of the same year Abu al-Abbas
was recognized as the new caliph in the mosque at Kufa.[citation needed] At this point Marwan mobilized his troops from Harran and advanced toward Iraq. In
January 750 the two forces met in the Battle of the Zab, and the Umayyads were defeated. Damascus fell to the Abbasids in April, and in August, Marwan was
killed in Egypt.
</item 34>

<item 35>
Umayyad Caliphate
This put Ali in a weak position even amongst his own supporters. The most vociferous opponents in Ali's camp were the very same people who had forced Ali into
the ceasefire. They broke away from Ali's force, rallying under the slogan, "arbitration belongs to God alone." This group came to be known as the Kharijites
("those who leave"). In 659 Ali's forces and the Kharijites met in the Battle of Nahrawan. Although Ali won the battle, the constant conflict had begun to
affect his standing, and in the following years some Syrians seem to have acclaimed Muawiyah as a rival caliph.
</item 35>

<item 36>
Israel
Since the existence of the earliest Jewish diaspora, many Jews have aspired to return to "Zion" and the "Land of Israel", though the amount of effort that
should be spent towards such an aim was a matter of dispute. The hopes and yearnings of Jews living in exile are an important theme of the Jewish belief system.
After the Jews were expelled from Spain in 1492, some communities settled in Palestine. During the 16th century, Jewish communities struck roots in the Four
Holy Cities—Jerusalem, Tiberias, Hebron, and Safed—and in 1697, Rabbi Yehuda Hachasid led a group of 1,500 Jews to Jerusalem. In the second half of the 18th
century, Eastern European opponents of Hasidism, known as the Perushim, settled in Palestine.
</item 36>

<item 37>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 37>

<item 38>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 38>

<item 39>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 39>

<item 40>
Portugal
After defeating the Visigoths in only a few months, the Umayyad Caliphate started expanding rapidly in the peninsula. Beginning in 711, the land that is now
Portugal became part of the vast Umayyad Caliphate's empire of Damascus, which stretched from the Indus river in the Indian sub-continent (now Pakistan) up to
the South of France, until its collapse in 750. That year the west of the empire gained its independence under Abd-ar-Rahman I with the establishment of the
Emirate of Córdoba. After almost two centuries, the Emirate became the Caliphate of Córdoba in 929, until its dissolution a century later in 1031 into no less
than 23 small kingdoms, called Taifa kingdoms.
</item 40>

<item 41>
Umayyad Caliphate
The Umayyads have met with a largely negative reception from later Islamic historians, who have accused them of promoting a kingship (mulk, a term with
connotations of tyranny) instead of a true caliphate (khilafa). In this respect it is notable that the Umayyad caliphs referred to themselves not as khalifat
rasul Allah ("successor of the messenger of God", the title preferred by the tradition), but rather as khalifat Allah ("deputy of God"). The distinction seems
to indicate that the Umayyads "regarded themselves as God's representatives at the head of the community and saw no need to share their religious power with, or
delegate it to, the emergent class of religious scholars." In fact, it was precisely this class of scholars, based largely in Iraq, that was responsible for
collecting and recording the traditions that form the primary source material for the history of the Umayyad period. In reconstructing this history, therefore,
it is necessary to rely mainly on sources, such as the histories of Tabari and Baladhuri, that were written in the Abbasid court at Baghdad.
</item 41>

<item 42>
Arab Islamic Republic
The Arab Islamic Republic ( "") was a proposed unification of Tunisia and Libya in 1974, agreed upon by Libyan head of state Muammar Gaddafi and Tunisian
President Habib Bourguiba. Additional countries — Morocco and Algeria — were later included in the proposal, which was never implemented.
</item 42>

<item 43>
British Empire
The British Mandate of Palestine, where an Arab majority lived alongside a Jewish minority, presented the British with a similar problem to that of India. The
matter was complicated by large numbers of Jewish refugees seeking to be admitted to Palestine following the Holocaust, while Arabs were opposed to the creation
of a Jewish state. Frustrated by the intractability of the problem, attacks by Jewish paramilitary organisations and the increasing cost of maintaining its
military presence, Britain announced in 1947 that it would withdraw in 1948 and leave the matter to the United Nations to solve. The UN General Assembly
subsequently voted for a plan to partition Palestine into a Jewish and an Arab state.
</item 43>

<item 44>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 44>

<item 45>
Mu'awiya ibn Hisham
Mu'awiya ibn Hisham () was an Arab general, the son of the Umayyad Caliph Hisham ibn Abd al-Malik (r. 723–743), who distinguished himself in the Arab–Byzantine
Wars. His son, Abd al-Rahman ibn Mu'awiya, was the founder of the Emirate of Córdoba and the Umayyad line of al-Andalus.
</item 45>

<item 46>
An-Nasir Dawud
An-Nasir Dawud was the son of Al-Mu'azzam, the Ayyubid Sultan of Damascus from 1218 to 1227. On his father's death, An-Nasir succeeded, but soon faced
opposition from his uncle, Al-Kamil of Egypt, who made war on him, conquering Jerusalem and Nablus. An-Nasir appealed for help to his other uncle, Al-Ashraf,
ruler of Harran. Al-Ashraf, however, betrayed his nephew, coming to an agreement with Al-Kamil to divide An-Nasir's lands between them - Al-Ashraf would take
Damascus and the north, while Al-Kamil took control of Palestine.
</item 46>

<item 47>
History of South Sudan
The lack of formal authority was filled in the 1850s by a set of powerful merchant princes. In the east Muhammad Ahmad al-Aqqad controlled much land, but the
most powerful was Al-Zubayr Rahma Mansur who came to control the Bahr el Ghazal and other parts of South Sudan. Al-Zubayr was a merchant from Khartoum, who
hired his own private army and marched south.
</item 47>

<item 48>
Middle Ages
Depopulation, deurbanisation, invasion, and movement of peoples, which had begun in Late Antiquity, continued in the Early Middle Ages. The barbarian invaders,
including various Germanic peoples, formed new kingdoms in what remained of the Western Roman Empire. In the 7th century, North Africa and the Middle East—once
part of the Eastern Roman Empire—came under the rule of the Caliphate, an Islamic empire, after conquest by Muhammad's successors. Although there were
substantial changes in society and political structures, the break with Antiquity was not complete. The still-sizeable Byzantine Empire survived in the east and
remained a major power. The empire's law code, the Code of Justinian, was rediscovered in Northern Italy in 1070 and became widely admired later in the Middle
Ages. In the West, most kingdoms incorporated the few extant Roman institutions. Monasteries were founded as campaigns to Christianise pagan Europe continued.
The Franks, under the Carolingian dynasty, briefly established the Carolingian Empire during the later 8th and early 9th century.
</item 48>

<item 49>
Umayyad Caliphate
The conflict was arduous and bloody, and the Arab army even suffered a major defeat at the Battle of Marj Ardabil in 730. Marwan ibn Muhammad, the future Marwan
II, finally ended the war in 737 with a massive invasion that is reported to have reached as far as the Volga, but the Khazars remained unsubdued.
</item 49>

<item 50>
Hellenistic period
During the Hellenistic period the importance of Greece proper within the Greek-speaking world declined sharply. The great centers of Hellenistic culture were
Alexandria and Antioch, capitals of Ptolemaic Egypt and Seleucid Syria respectively. The conquests of Alexander greatly widened the horizons of the Greek world,
making the endless conflicts between the cities which had marked the 5th and 4th centuries BC seem petty and unimportant. It led to a steady emigration,
particularly of the young and ambitious, to the new Greek empires in the east. Many Greeks migrated to Alexandria, Antioch and the many other new Hellenistic
cities founded in Alexander's wake, as far away as modern Afghanistan and Pakistan.
</item 50>

<item 51>
1948 Arab–Israeli War
On 15 May 1948, the ongoing civil war transformed into an inter-state conflict between Israel and the Arab states, following the Israeli Declaration of
Independence the previous day. A combined invasion by Egypt, Jordan and Syria, together with expeditionary forces from Iraq, entered Palestine -- Jordan having
declared privately to Yishuv emissaries on 2 May that it would abide by a decision not to attack the Jewish state. The invading forces took control of the Arab
areas and immediately attacked Israeli forces and several Jewish settlements. The 10 months of fighting, interrupted by several truce periods, took place mostly
on the former territory of the British Mandate and for a short time also in the Sinai Peninsula and southern Lebanon.
</item 51>

<item 52>
Armenia
During the late 6th century BC, the first geographical entity that was called Armenia by neighboring populations was established under the Orontid Dynasty
within the Achaemenid Empire, as part of the latters' territories. The kingdom became fully sovereign from the sphere of influence of the Seleucid Empire in 190
BC under King Artaxias I and begun the rule of the Artaxiad dynasty. Armenia reached its height between 95 and 66 BC under Tigranes the Great, becoming the most
powerful kingdom of its time east of the Roman Republic.
</item 52>

<item 53>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 53>

<item 54>
Ottoman Empire
With Constantinople as its capital and control of lands around the Mediterranean basin, the Ottoman Empire was at the centre of interactions between the Eastern
and Western worlds for six centuries. Following a long period of military setbacks against European powers, the Ottoman Empire gradually declined into the late
nineteenth century. The empire allied with Germany in the early 20th century, with the imperial ambition of recovering its lost territories, joining in World
War I to achieve this ambition on the side of Germany and the Central Powers. While the Empire was able to largely hold its own during the conflict, it was
struggling with internal dissent, especially with the Arab Revolt in its Arabian holdings. Starting before the war, but growing increasingly common and violent
during it, major atrocities were committed by the Ottoman government against the Armenians, Assyrians and Pontic Greeks. The Empire's defeat and the occupation
of part of its territory by the Allied Powers in the aftermath of World War I resulted in the emergence of a new state, Turkey, in the Ottoman Anatolian
heartland following the Turkish War of Independence, as well as the founding of modern Balkan and Middle Eastern states and the partitioning of the Ottoman
Empire.
</item 54>

<item 55>
Battle of Balanjar (650s)
The Battle of Balanjar was a battle that took place during the First Khazar-Arab War between the armies of the Khazar Khaganate and the Caliphate, whose
commanding general was Abd ar-Rahman ibn Rabiah.
</item 55>

<item 56>
Province of Maryland
The Province of Maryland was an English and later British colony in North America that existed from 1632 until 1776, when it joined the other twelve of the
Thirteen Colonies in rebellion against Great Britain and became the U.S. state of Maryland. Its first settlement and capital was St. Mary's City, in the
southern end of St. Mary's County, which is a peninsula in the Chesapeake Bay and is also bordered by four tidal rivers.
</item 56>

<item 57>
Siege of Jerusalem (636–637)
In 634, Abu Bakr died and was succeeded by Umar, who continued his own war of conquest. In May 636, Emperor Heraclius launched a major expedition to regain the
lost territory, but his army was defeated decisively at the Battle of Yarmouk in August 636. Thereafter, Abu Ubaidah, the Muslim commander - in - chief of the
Rashidun army in Syria, held a council of war in early October 636 to discuss future plans. Opinions of objectives varied between the coastal city of Caesarea
and Jerusalem. Abu Ubaidah could see the importance of both these cities, which had resisted all Muslim attempts at capture. Unable to decide on the matter, he
wrote to Caliph Umar for instructions. In his reply, the caliph ordered them to capture the latter. Accordingly, Abu Ubaidah marched towards Jerusalem from
Jabiya, with Khalid ibn Walid and his mobile guard leading the advance. The Muslims arrived at Jerusalem around early November, and the Byzantine garrison
withdrew into the fortified city.
</item 57>

<item 58>
Zubarah
Zubarah (), also referred to as Al Zubarah or Az Zubarah, is a ruined and ancient fort located on the north western coast of the Qatar peninsula in the Al
Shamal municipality, about 105 km from the Qatari capital of Doha. It was founded by Shaikh Muhammed bin Khalifa, the founder father of Al Khalifa royal family
of Bahrain, the main and principal Utub tribe in the first half of the eighteenth century. It was designated a UNESCO World Heritage Site in 2013.
</item 58>

<item 59>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 59>

<item 60>
Jibrell Ali Salad
President Jibrell Ali Salaad was born 1939 in Laasqoray in Sanaag region of Somalia. His full name is Jibrell Ali Salaad Aadan Garaad Awl. He is a member of the
Warsangeli Royal family, one of the oldest royal dynasties in Somalia which dates back to the 13th century.
</item 60>

<item 61>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 61>

<item 62>
Egypt
Egypt has one of the longest histories of any modern country, arising in the tenth millennium BC as one of the world's first nation states. Considered a cradle
of civilisation, Ancient Egypt experienced some of the earliest developments of writing, agriculture, urbanisation, organised religion and central government.
Iconic monuments such as the Giza Necropolis and its Great Sphinx, as well the ruins of Memphis, Thebes, Karnak, and the Valley of the Kings, reflect this
legacy and remain a significant focus of archaeological study and popular interest worldwide. Egypt's rich cultural heritage is an integral part of its national
identity, having endured, and at times assimilated, various foreign influences, including Greek, Persian, Roman, Arab, Ottoman, and European. Although
Christianised in the first century of the Common Era, it was subsequently Islamised due to the Islamic conquests of the seventh century.
</item 62>

<item 63>
Ur
Ur (Sumerian: Urim; Sumerian Cuneiform: 𒋀𒀕𒆠 URIM or 𒋀𒀊𒆠 URIM; Akkadian: Uru; Arabic: أور ‎ ‎) was an important Sumerian city - state in ancient Mesopotamia,
located at the site of modern Tell el - Muqayyar (Arabic: تل المقير ‎ ‎) in south Iraq's Dhi Qar Governorate. Although Ur was once a coastal city near the mouth
of the Euphrates on the Persian Gulf, the coastline has shifted and the city is now well inland, on the south bank of the Euphrates, 16 kilometres (9.9 mi) from
Nasiriyah in modern - day Iraq.
</item 63>

<item 64>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 64>

<item 65>
Partition of the Ottoman Empire
On the Arabian Peninsula, the Arabs were able to establish a number of independent states. In 1916 Hussein bin Ali, Sharif of Mecca, established the Kingdom of
Hejaz, while the Emirate of Riyadh was transformed into the Sultanate of Nejd. In 1926 the Kingdom of Nejd and Hejaz was formed, which in 1932 became the
kingdom of Saudi Arabia. The Mutawakkilite Kingdom of Yemen became independent in 1918, while the Arab States of the Persian Gulf became de facto British
protectorates, with some internal autonomy.
</item 65>

<item 66>
History of Saudi Arabia
For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers
in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist.
Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a
series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
</item 66>

<item 67>
Umayyad Caliphate
Ali's son Hasan (the second Imam for the Shias), accepted Muawiyah as Caliph on the condition that he be just to the people and keep them safe and secure, and
that he not establish a dynasty to rule after his death. In spite of the latter condition, this marked the beginning of the Umayyad dynasty, with its capital in
Damascus.
</item 67>

<item 68>
Gulf War
The Gulf War (2 August 1990 -- 28 February 1991), codenamed Operation Desert Shield (2 August 1990 -- 17 January 1991) for operations leading to the buildup of
troops and defence of Saudi Arabia and Operation Desert Storm (17 January 1991 -- 28 February 1991) in its combat phase, was a war waged by coalition forces
from 35 nations led by the United States against Iraq in response to Iraq's invasion and annexation of Kuwait.
</item 68>

<item 69>
Normans
Norman cultural and military influence spread from these new European centres to the Crusader states of the Near East, where their prince Bohemond I founded the
Principality of Antioch in the Levant, to Scotland and Wales in Great Britain, to Ireland, and to the coasts of north Africa and the Canary Islands.
</item 69>

<item 70>
Imperialism
With Istanbul as its capital and control of lands around the Mediterranean basin, the Ottoman Empire was at the center of interactions between the Eastern and
Western worlds for six centuries. Following a long period of military setbacks against European powers, the Ottoman Empire gradually declined into the late
nineteenth century. The empire allied with Germany in the early 20th century, with the imperial ambition of recovering its lost territories, but it dissolved in
the aftermath of World War I, leading to the emergence of the new state of Turkey in the Ottoman Anatolian heartland, as well as the creation of modern Balkan
and Middle Eastern states, thus ending Turkish colonial ambitions.
</item 70>

<item 71>
Ottoman Empire
The Ottoman Navy vastly contributed to the expansion of the Empire's territories on the European continent. It initiated the conquest of North Africa, with the
addition of Algeria and Egypt to the Ottoman Empire in 1517. Starting with the loss of Greece in 1821 and Algeria in 1830, Ottoman naval power and control over
the Empire's distant overseas territories began to decline. Sultan Abdülaziz (reigned 1861–1876) attempted to reestablish a strong Ottoman navy, building the
largest fleet after those of Britain and France. The shipyard at Barrow, England, built its first submarine in 1886 for the Ottoman Empire.
</item 71>

<item 72>
Umayyad Caliphate
Most historians[who?] consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty, even though he was the first to assert the
Umayyads' right to rule on a dynastic principle. It was really the caliphate of Uthman Ibn Affan (644–656), a member of Umayyad clan himself, that witnessed the
revival and then the ascendancy of the Umayyad clan to the corridors of power. Uthman placed some of the trusted members of his clan at prominent and strong
positions throughout the state. Most notable was the appointment of Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor, which created a stir among
the Hashimite companions of Muhammad, as Marwan along with his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his
lifetime. Uthman also appointed as governor of Kufa his half-brother, Walid ibn Uqba, who was accused by Hashmites of leading prayer while under the influence
of alcohol.
</item 72>

<item 73>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 73>

<item 74>
Africa
In the late 19th century, the European imperial powers engaged in a major territorial scramble and occupied most of the continent, creating many colonial
territories, and leaving only two fully independent states: Ethiopia (known to Europeans as ``Abyssinia ''), and Liberia. Egypt and Sudan were never formally
incorporated into any European colonial empire; however, after the British occupation of 1882, Egypt was effectively under British administration until 1922.
</item 74>

<item 75>
Mediterranean Basin
In biogeography, the Mediterranean Basin  (also known as the Mediterranean region or sometimes Mediterranea) is the region of lands around the Mediterranean Sea
that have a Mediterranean climate, with mild, rainy winters and hot, dry summers, which supports characteristic Mediterranean forests, woodlands, and scrub
vegetation.
</item 75>

<item 76>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 76>

<item 77>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 77>

<item 78>
Song of Songs
The Song offers no clue to its author or to the date, place, or circumstances of its composition. The superscription states that it is ``Solomon's '', but even
if this is meant to identify the author, it can not be read as strictly as a similar modern statement. The most reliable evidence for its date is its language:
Aramaic gradually replaced Hebrew after the end of the Babylonian exile in the late 6th century BCE, and the evidence of vocabulary, morphology, idiom and
syntax clearly points to a late date, centuries after King Solomon to whom it is traditionally attributed. It has parallels with Mesopotamian and Egyptian love
poetry from the first half of the 1st millennium, and with the pastoral idylls of Theocritus, a Greek poet who wrote in the first half of the 3rd century; as a
result of these conflicting signs, speculation ranges from the 10th to the 2nd centuries BCE, with the language supporting a date around the 3rd century.
</item 78>

<item 79>
Umayyad Caliphate
The heavy engines, siege machines and baggage were carried on camels behind the army.
</item 79>

<item 80>
Umayyad Caliphate
From the caliphate's north-western African bases, a series of raids on coastal areas of the Visigothic Kingdom paved the way to the permanent occupation of most
of Iberia by the Umayyads (starting in 711), and on into south-eastern Gaul (last stronghold at Narbonne in 759). Hisham's reign witnessed the end of expansion
in the west, following the defeat of the Arab army by the Franks at the Battle of Tours in 732. In 739 a major Berber Revolt broke out in North Africa, which
was subdued only with difficulty, but it was followed by the collapse of Umayyad authority in al-Andalus. In India the Arab armies were defeated by the south
Indian Chalukya dynasty and by the north Indian Pratiharas Dynasty in the 8th century and the Arabs were driven out of India. In the Caucasus, the confrontation
with the Khazars peaked under Hisham: the Arabs established Derbent as a major military base and launched several invasions of the northern Caucasus, but failed
to subdue the nomadic Khazars.
</item 80>

<item 81>
Punjab, Pakistan
The Punjabis followed a diverse plethora of faiths, mainly comprising Hinduism[citation needed] , when the Muslim Umayyad army led by Muhammad bin Qasim
conquered Sindh and Southern Punjab in 712, by defeating Raja Dahir. The Umayyad Caliphate was the second Islamic caliphate established after the death of
Muhammad. It was ruled by the Umayyad dynasty, whose name derives from Umayya ibn Abd Shams, the great-grandfather of the first Umayyad caliph. Although the
Umayyad family originally came from the city of Mecca, their capital was Damascus. Muhammad bin Qasim was the first to bring message of Islam to the population
of Punjab.[citation needed] Punjab was part of different Muslim Empires consisting of Afghans and Turkic peoples in co-operation with local Punjabi tribes and
others.[citation needed] In the 11th century, during the reign of Mahmud of Ghazni, the province became an important centre with Lahore as its second
capital[citation needed] of the Ghaznavid Empire based out of Afghanistan.
</item 81>

<item 82>
History of Maryland
The recorded history of Maryland dates back to when Europeans began exploring the area, starting with the Italian / Venetian John Cabot (c. 1450 -- c. 1500),
exploring the coast of the continent of North America for England in 1498. The first European settlements were made in 1634, when the English arrived in
significant numbers and created a permanent colony. Maryland was notable for having been established with religious freedom for Roman Catholics. Like other
colonies of the Chesapeake Bay, its economy was based on tobacco as a commodity crop, cultivated primarily by African slave labor, although many young people
came from Britain as indentured servants in the early years.
</item 82>

<item 83>
British Empire
The foundations of the British Empire were laid when England and Scotland were separate kingdoms. In 1496 King Henry VII of England, following the successes of
Spain and Portugal in overseas exploration, commissioned John Cabot to lead a voyage to discover a route to Asia via the North Atlantic. Cabot sailed in 1497,
five years after the European discovery of America, and although he successfully made landfall on the coast of Newfoundland (mistakenly believing, like
Christopher Columbus, that he had reached Asia), there was no attempt to found a colony. Cabot led another voyage to the Americas the following year but nothing
was heard of his ships again.
</item 83>

<item 84>
Abraham Shimonaya
Mar Abraham Shimonaya (or "Shem'onaya", circa 1862–1915) was a Bishop of the Assyrian Church of the East who converted to Catholicism in 1903 and joined the
Chaldean Catholic Church. Between 1903 and his death in 1915 he was bishop of the Chaldean diocese of Hakkari.
</item 84>

<item 85>
Cyprus
The island would serve Britain as a key military base for its colonial routes. By 1906, when the Famagusta harbour was completed, Cyprus was a strategic naval
outpost overlooking the Suez Canal, the crucial main route to India which was then Britain's most important overseas possession. Following the outbreak of the
First World War and the decision of the Ottoman Empire to join the war on the side of the Central Powers, on 5 November 1914 the British Empire formally annexed
Cyprus and declared the Ottoman Khedivate of Egypt and Sudan a Sultanate and British protectorate.
</item 85>

<item 86>
Umayyad Caliphate
Mu'awiyah introduced postal service, Abd al-Malik extended it throughout his empire, and Walid made full use of it. The Umayyad Caliph Abd al-Malik developed a
regular postal service. Umar bin Abdul-Aziz developed it further by building caravanserais at stages along the Khurasan highway. Relays of horses were used for
the conveyance of dispatches between the caliph and his agents and officials posted in the provinces. The main highways were divided into stages of 12 miles (19
km) each and each stage had horses, donkeys or camels ready to carry the post. Primarily the service met the needs of Government officials, but travellers and
their important dispatches were also benefitted by the system. The postal carriages were also used for the swift transport of troops. They were able to carry
fifty to a hundred men at a time. Under Governor Yusuf bin Umar, the postal department of Iraq cost 4,000,000 dirhams a year.
</item 86>

<item 87>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 87>

<item 88>
Northwest Passage
For centuries, European explorers sought a navigable passage as a possible trade route to Asia. An ice - bound northern route was discovered in 1850 by the
Irish explorer Robert McClure; it was through a more southerly opening in an area explored by the Scotsman John Rae in 1854 that Norwegian Roald Amundsen made
the first complete passage in 1903 -- 1906. Until 2009, the Arctic pack ice prevented regular marine shipping throughout most of the year. Arctic sea ice
decline has rendered the waterways more navigable for ice navigation.
</item 88>

<item 89>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 89>

<item 90>
Egypt
The Byzantines were able to regain control of the country after a brief Sasanian Persian invasion early in the 7th century amidst the Byzantine–Sasanian War of
602–628 during which they established a new short-lived province for ten years known as Sasanian Egypt, until 639–42, when Egypt was invaded and conquered by
the Islamic Empire by the Muslim Arabs. When they defeated the Byzantine Armies in Egypt, the Arabs brought Sunni Islam to the country. Early in this period,
Egyptians began to blend their new faith with indigenous beliefs and practices, leading to various Sufi orders that have flourished to this day. These earlier
rites had survived the period of Coptic Christianity.
</item 90>

<item 91>
Middle Ages
As Western Europe witnessed the formation of new kingdoms, the Eastern Roman Empire remained intact and experienced an economic revival that lasted into the
early 7th century. There were fewer invasions of the eastern section of the empire; most occurred in the Balkans. Peace with Persia, the traditional enemy of
Rome, lasted throughout most of the 5th century. The Eastern Empire was marked by closer relations between the political state and Christian Church, with
doctrinal matters assuming an importance in eastern politics that they did not have in Western Europe. Legal developments included the codification of Roman
law; the first effort—the Theodosian Code—was completed in 438. Under Emperor Justinian (r. 527–565), another compilation took place—the Corpus Juris Civilis.
Justinian also oversaw the construction of the Hagia Sophia in Constantinople and the reconquest of North Africa from the Vandals and Italy from the Ostrogoths,
under Belisarius (d. 565). The conquest of Italy was not complete, as a deadly outbreak of plague in 542 led to the rest of Justinian's reign concentrating on
defensive measures rather than further conquests.
</item 91>

<item 92>
Eritrea
Eritrea (/ ˌɛrɪˈtreɪ. ə / or / ˌɛrɪˈtriːə /; Tigrinya: ኤርትራ, listen (help info)), officially the State of Eritrea, is a country in the Horn of Africa, with its
capital at Asmara. It is bordered by Sudan in the west, Ethiopia in the south, and Djibouti in the southeast. The northeastern and eastern parts of Eritrea have
an extensive coastline along the Red Sea. The nation has a total area of approximately 117,600 km (45,406 sq mi), and includes the Dahlak Archipelago and
several of the Hanish Islands. Its toponym Eritrea is based on the Greek name for the Red Sea (Ἐρυθρὰ Θάλασσα Erythra Thalassa), which was first adopted for
Italian Eritrea in 1890.
</item 92>

<item 93>
The World (archipelago)
The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a
world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from
Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was
originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist
companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
</item 93>

<item 94>
Shamal (wind)
A shamal (, 'north') is a northwesterly wind blowing over Iraq and the Persian Gulf states (including Saudi Arabia and Kuwait), often strong during the day, but
decreasing at night. This weather effect occurs anywhere from once to several times a year, mostly in summer but sometimes in winter. The resulting wind
typically creates large sandstorms that impact Iraq, most sand having been picked up from Jordan and Syria.
</item 94>

<item 95>
Ottoman Empire
The economic structure of the Empire was defined by its geopolitical structure. The Ottoman Empire stood between the West and the East, thus blocking the land
route eastward and forcing Spanish and Portuguese navigators to set sail in search of a new route to the Orient. The Empire controlled the spice route that
Marco Polo once used. When Vasco da Gama bypassed Ottoman controlled routes and established direct trade links with India in 1498, and Christopher Columbus
first journeyed to the Bahamas in 1492, the Ottoman Empire was at its zenith.
</item 95>

<item 96>
Iran
Iran (/aɪˈræn/ or i/ɪˈrɑːn/; Persian: Irān – ایران‎‎ [ʔiːˈɾɒːn] ( listen)), also known as Persia (/ˈpɜːrʒə/ or /ˈpɜːrʃə/), officially the Islamic Republic of
Iran (جمهوری اسلامی ایران – Jomhuri ye Eslāmi ye Irān [d͡ʒomhuːˌɾije eslɒːˌmije ʔiːˈɾɒːn]), is a sovereign state in Western Asia. It is bordered to the
northwest by Armenia, the de facto Nagorno-Karabakh Republic, and Azerbaijan; to the north by Kazakhstan and Russia across the Caspian Sea; to the northeast by
Turkmenistan; to the east by Afghanistan and Pakistan; to the south by the Persian Gulf and the Gulf of Oman; and to the west by Turkey and Iraq.
</item 96>

<item 97>
Palermo
The city was founded in 734 BC by the Phoenicians as Ziz ('flower'). Palermo then became a possession of Carthage, before becoming part of the Roman Republic,
the Roman Empire and eventually part of the Byzantine Empire, for over a thousand years. The Greeks named the city Panormus meaning 'complete port'. From 831 to
1072 the city was under Arab rule during the Emirate of Sicily when the city first became a capital. The Arabs shifted the Greek name into Balarm, the root for
Palermo's present-day name. Following the Norman reconquest, Palermo became the capital of a new kingdom (from 1130 to 1816), the Kingdom of Sicily and the
capital of the Holy Roman Empire under Frederick II Holy Roman Emperor and Conrad IV of Germany, King of the Romans. Eventually Sicily would be united with the
Kingdom of Naples to form the Kingdom of the Two Sicilies until the Italian unification of 1860.
</item 97>

<item 98>
French Algeria
Shortly after Louis Philippe's constitutional monarchy was overthrown in the revolution of 1848, the new government of the Second Republic ended Algeria's
status as a colony and declared in the 1848 Constitution the occupied lands an integral part of France. Three civil territories -- Alger, Oran, and Constantine
-- were organized as Departments of France (local administrative units) under a civilian government. This made them a part of France proper as opposed to a
colony. For the first time, French citizens in the civil territories elected their own councils and mayors; Muslims had to be appointed, could not hold more
than one - third of council seats, and could not serve as mayors or assistant mayors. The administration of territories outside the zones settled by colons
remained under the French Army. Local Muslim administration was allowed to continue under the supervision of French Army commanders, charged with maintaining
order in newly pacified regions, and the bureaux arabes. Theoretically, these areas were closed to European colonization.
</item 98>

<item 99>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 99>

<item 100>
Mawdud
In 1113 Toghtekin of Damascus, tired of the ravages by the Christian forces against his territories, appealed to Mawdud to join him to invade the Kingdom of
Jerusalem. The two pillaged Galilee and besieged Tiberias, though without being able to capture it. On June 28, however, the Muslims defeated King Baldwin I of
Jerusalem's army at the Battle of Al-Sannabra. Reinforcements saved the Christian forces from total annihilation and prevented the Muslim commanders from
exploiting the victory, and ultimately forced them to retreat to Damascus due to a lack of supplies.
</item 100>
=== END ITEM id=da0c73e9465e6ede ===
