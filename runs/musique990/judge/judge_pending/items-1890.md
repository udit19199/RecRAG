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

This file has 2 items.

=== ITEM id=d0b8c9c9d45e5d45 ===
Gold sentences and facts:
Sentence 0: Amanollah Khan Zia' os-Soltan (also Amanollah Khan Donboli "Nazer ol-Ayaleh" "Zia' os-Soltan") was an Iranian aristocrat and politician at Qajar court during the time of Mozaffar ad-Din Shah, Mohammad Ali Shah and Ahmad Shah Qajar and hero of the Persian Constitutional Revolution.
  Fact 0.0: Amanollah Khan Zia' os-Soltan was also known as Amanollah Khan Donboli "Nazer ol-Ayaleh" "Zia' os-Soltan".
  Fact 0.1: Amanollah Khan Zia' os-Soltan was an Iranian aristocrat.
  Fact 0.2: Amanollah Khan Zia' os-Soltan was an Iranian politician.
  Fact 0.3: Amanollah Khan Zia' os-Soltan was at the Qajar court during the time of Mozaffar ad-Din Shah, Mohammad Ali Shah and Ahmad Shah Qajar.
  Fact 0.4: Amanollah Khan Zia' os-Soltan was a hero of the Persian Constitutional Revolution.
Sentence 1: Mahmoud Mirza (9 October 1905 – 2 July 1988) Iranian prince of Qajar Dynasty, was the son of Mohammad Ali Shah Qajar.
  Fact 1.0: Mahmoud Mirza was born on 9 October 1905.
  Fact 1.1: Mahmoud Mirza died on 2 July 1988.
  Fact 1.2: Mahmoud Mirza was an Iranian prince of the Qajar Dynasty.
  Fact 1.3: Mahmoud Mirza was the son of Mohammad Ali Shah Qajar.

Retrieved items:
<item 1>
Ribal al-Assad
Ribal al-Assad was born in Damascus, the 13th of 16 siblings. He is the son of Rifaat al-Assad and his third wife Line Al-Khayer, sister in law of the late
Saudi king Abdullah bin Abdulaziz, and is thus a member of the al-Assad family. His father, Rifaat al-Assad, a younger brother of the late President Hafez
Al-Assad, was a powerful security chief and commander of the Defense Companies, who was responsible for the 1982 Hama massacre. After attempting a coup d'état,
he and his family went into exile in France, then the UK. Ribal, at the age of 9, and his family then moved to Paris, where he continued to live until the age
of 16. At the age of 16, Ribal al-Assad began High School in New York and Houston, before attending university in Boston.
</item 1>

<item 2>
Sheikh Mukhtar Mohamed Hussein
Sheikh Mukhtar Mohamed Hussein (, ‎; 1912 – June 12, 2012) was the speaker of the Somali parliament, and briefly an interim President of Somalia in 1969.
</item 2>

<item 3>
Khair Bakhsh Marri
Khair Bakhsh Marri had received his early education in Kohlu and higher education from Aitchison College, Lahore. Khair Bakhsh Marri had six sons — Balach
Marri, Changez Marri, Hyrbyair Marri, Ghazan Marri, Hamza Marri and Mehran Marri.
</item 3>

<item 4>
An-Nasir Dawud
An-Nasir Dawud was the son of Al-Mu'azzam, the Ayyubid Sultan of Damascus from 1218 to 1227. On his father's death, An-Nasir succeeded, but soon faced
opposition from his uncle, Al-Kamil of Egypt, who made war on him, conquering Jerusalem and Nablus. An-Nasir appealed for help to his other uncle, Al-Ashraf,
ruler of Harran. Al-Ashraf, however, betrayed his nephew, coming to an agreement with Al-Kamil to divide An-Nasir's lands between them - Al-Ashraf would take
Damascus and the north, while Al-Kamil took control of Palestine.
</item 4>

<item 5>
Abdullah Khadr
Abdullah Khadr was born in 1981 in Ottawa, Ontario, Canada as the second child and first son to Ahmed Khadr and his wife Maha el-Samnah, while his father was
still in graduate school in computer science. As a child, Abdullah claimed his vision of Jannah (paradise) involved fast cars. He was the oldest of five boys,
and had two sisters, one older and one much younger.
</item 5>

<item 6>
Amanollah Khan Zia' os-Soltan
Amanollah Khan Zia' os-Soltan (also Amanollah Khan Donboli "Nazer ol-Ayaleh" "Zia' os-Soltan") was an Iranian aristocrat and politician at Qajar court during
the time of Mozaffar ad-Din Shah, Mohammad Ali Shah and Ahmad Shah Qajar and hero of the Persian Constitutional Revolution.
</item 6>

<item 7>
David Rabeeya
David Rabeeya is an Iraqi Jew born in Baghdad, Iraq. He and his family later moved to Israel in about 1951. In about 1970, he moved to the United States. Over
the years, Dr. Rabeeya has taught countless students, in all schooling environments-high school, university, and elementary school. He has grown to accept all
different cultures and religions over his lifetime, as an Arab Jew. A prolific author, Dr. Rabeeya has written many books on many subjects, but they tend to
focus on the Middle East and the relationship between Jews and other groups. He currently works as a teacher for Middle and High School students.
</item 7>

<item 8>
Abdolali Bazargan
Abdolali Bazargan ( ; born 14 August 1943 in Tehran, Iran) is an Iranian liberal politician, writer and intellectual who is current deputy leader of Freedom
Movement of Iran. He was one of five major figures in the Green Movement to author a manifesto calling for the resignation of Iranian President Mahmoud
Ahmadinejad in 2009.
</item 8>

<item 9>
Ibrahim Shoukry
Ibrahim Shoukry was born on September 22, 1916 in Cairo to a wealthy well-reputed Egyptian family, son of Mahmoud Pasha Shoukry.
</item 9>

<item 10>
Shaker Mahmoud
Shaker Mahmoud Hamza (born 5 May 1960) is an Iraqi football midfielder who played for Iraq in the 1986 FIFA World Cup. He also played for Al-Shabab.
</item 10>

<item 11>
Umayyad Caliphate
Ali was assassinated in 661 by a Kharijite partisan. Six months later in the same year, in the interest of peace, Hasan ibn Ali, highly regarded for his wisdom
and as a peacemaker, and the Second Imam for the Shias, and the grandson of Muhammad, made a peace treaty with Muawiyah I. In the Hasan-Muawiya treaty, Hasan
ibn Ali handed over power to Muawiya on the condition that he be just to the people and keep them safe and secure, and after his death he not establish a
dynasty. This brought to an end the era of the Rightly Guided Caliphs for the Sunnis, and Hasan ibn Ali was also the last Imam for the Shias to be a Caliph.
Following this, Mu'awiyah broke the conditions of the agreement and began the Umayyad dynasty, with its capital in Damascus.
</item 11>

<item 12>
Dmitri N. Smirnov (footballer)
Dmitri Nikolayevich Smirnov (; born 9 November 1980 in Moscow) is a Russian footballer. He is not related to Dmitry Alexandrovich Smirnov with whom he played on
the same team for several years for FC Torpedo-ZIL Moscow, Luch and Tom. To avoid confusion, he is usually referred to as Dmitri N. Smirnov.
</item 12>

<item 13>
Umayyad Caliphate
The Hashimiyya movement (a sub-sect of the Kaysanites Shia), led by the Abbasid family, overthrew the Umayyad caliphate. The Abbasids were members of the Hashim
clan, rivals of the Umayyads, but the word "Hashimiyya" seems to refer specifically to Abu Hashim, a grandson of Ali and son of Muhammad ibn al-Hanafiyya.
According to certain traditions, Abu Hashim died in 717 in Humeima in the house of Muhammad ibn Ali, the head of the Abbasid family, and before dying named
Muhammad ibn Ali as his successor. This tradition allowed the Abbasids to rally the supporters of the failed revolt of Mukhtar, who had represented themselves
as the supporters of Muhammad ibn al-Hanafiyya.
</item 13>

<item 14>
Mahmoud Salem
Mahmoud Salem (; 1931 - 24 February 2013) was an eminent Egyptian author who was known for children books and mystery series.
</item 14>

<item 15>
Azam Taleghani
Born in Iran, Taleghani is the daughter of Ayatollah Mahmoud Taleghani. She served time in prison during the Pahlavi regime. After the Iranian Revolution she
was a member of the Iranian parliament, founded "Jame'e Zanan Mosalman" (Society of Muslim women), and published "Payam e Hajar" Weekly, an Islamic journal
about women and women's rights. In 2003 she protested against the death of Zahra Kazemi. Both in 2001 and 2009, Taleghani submitted her candidacy for Iran's
presidential elections, but, like all women's candidacies, her candidacy was rejected by Iran's Guardian Council .
</item 15>

<item 16>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 16>

<item 17>
Hatef Esfahani
Hatef Esfahani was born in Isfahan (Esfahan), a central province of Iran, and most likely he died there in 1783. (Some documents also indicate that he died in
1777). Hatef's date of birth is unknown. He was contemporary to at least seven rulers of Iran, namely Shah Rukh of Persia (ruled 1748–1796), Karim Khan Zand (r.
1760–1779), Abolfath Khan, Mohammad Ali Khan, Sadiq Khan Zand, and Ali Murad Khan (all from Zand dynasty who ruled 1779–1785), and Agha Mohammad Khan, the
founder of Qajar dynasty (r. 1781–1797). He studied mathematics, medicine, philosophy, literature, and foreign languages (Turkish and Arabic). He had a son and
a daughter. His daughter, named Beygom, married poet Mirza Ali Akbar Naziri.
</item 17>

<item 18>
Chaya Mushka Schneersohn
Chaya Mushka Schneersohn was the daughter of Rabbi Dovber Schneuri, the second Rebbe of the Chabad Hasidic movement, and the wife of Rabbi Menachem Mendel
Schneersohn the third Rebbe.
</item 18>

<item 19>
Mahmoud Shakibi
Mahmoud Shakibi (born 1922 in Tehran, Iran) is a retired Iranian football player who played for Iran national football team and Shahin F.C. in the 1940s &
1950s.
</item 19>

<item 20>
Tahmasp I
Tahmasp I (; , ) (22 February 1514 – 14 May 1576) was an influential Shah of Iran, who enjoyed the longest reign of any member of the Safavid dynasty. He was
the son and successor of Ismail I.
</item 20>

<item 21>
Pir Syed Muhammad Binyamin Rizvi
Pir Syed Muhammad Binyamin Rizvi (Urdu: پیر سید محمد بنیامین رضوی)date of Birth 15 Aug 1959 date of Death 24 June 2004) was a Pakistani politician. He was the
oldest son of Pir Syed Mohammad Yaqoob Shah (a famous spiritual and religious scholar, and member of provincial assembly who died on 31 August 1991). On 24 June
2004 he was brutally murdered in Lahore near his House. He is buried next to his father late Pir Syed Mohammad Yaqoob Shah in his home town Phalia.
</item 21>

<item 22>
Naji Shushan
Naji Shushan (; born January 14, 1981 in Tripoli, Libya) is a Libyan football defender currently playing for Alahly. He was a member of the Libya national
football team.
</item 22>

<item 23>
Bahram Mirza
Bahram Mirza Moezz-od-Dowleh Qajar (1806–1882) () was the second son of Abbas Mirza who was the youngest son of Fat'h Ali Shah Qajar. He was an educated and
erudite man expert on many subjects, which won him the nickname of "Mollah Bahram" (Knowledgeable Bahram). As the uncle of Naser al-Din Shah, he was the
minister of justice during his reign.
</item 23>

<item 24>
Avicenna
Avicenna was born c. 980 in Afšana, a village near Bukhara (in present-day Uzbekistan), the capital of the Samanids, a Persian dynasty in Central Asia and
Greater Khorasan. His mother, named Setareh, was from Bukhara; his father, Abdullah, was a respected Ismaili scholar from Balkh, an important town of the
Samanid Empire, in what is today Balkh Province, Afghanistan, although this is not universally agreed upon. His father worked in the government of Samanid in
the village Kharmasain, a Sunni regional power. After five years, his younger brother, Mahmoud, was born. Avicenna first began to learn the Quran and literature
in such a way that when he was ten years old he had essentially learned all of them.
</item 24>

<item 25>
Noora
"Noora (The Kiss of Life)" is the first fiction film directed by Mahmoud Shoolizadeh, it has participated in major international film festivals and has won many
awards.
</item 25>

<item 26>
Ali
Ali was born inside the sacred sanctuary of the Kaaba in Mecca, the holiest place in Islam, to Abu Talib and Fatimah bint Asad. He was the first male who
accepted Islam, and, according to some authors, the first Muslim. Ali protected Muhammad from an early age and took part in almost all the battles fought by the
nascent Muslim community. After migrating to Medina, he married Muhammad's daughter Fatimah. He was appointed caliph by Muhammad's companions in 656, after
Caliph Uthman ibn Affan was assassinated. Ali's reign saw civil wars and in 661, he was attacked and assassinated by a Kharijite while praying in the Great
Mosque of Kufa, being martyred two days later.Ali is important to both Shias and Sunnis, politically and spiritually. The numerous biographical sources about
Ali are often biased according to sectarian lines, but they agree that he was a pious Muslim, devoted to the cause of Islam and a just ruler in accordance with
the Qur'an and the Sunnah.
</item 26>

<item 27>
Mirza Mehdy Ispahani
Mirza Mehdy Ispahani (also known as Sadri Ispahani) (1923–2004), son of Mirza Ahmad Ispahani, was Chairman of M.M. Ispahani from 1949 till 2004. Mirza Ali
Behrouze Ispahani, son of Mirza Mehdy Ispahani was elected as the Chairman of M.M. Ispahani in 2004.
</item 27>

<item 28>
Mahmoud Ahmadinejad
Mahmoud Ahmadinejad ( ), born Mahmoud Sabbaghian (, 28 October 1956), is an Iranian politician who served as the sixth President of Iran from 2005 to 2013. He
was also the main political leader of the Alliance of Builders of Islamic Iran, a coalition of conservative political groups in the country.
</item 28>

<item 29>
Khosrow Mirza
Prince Khosrow Mirza (1811–1883), Persian Prince of Qajar Dynasty, was the 7th son of Abbas Mirza and brother of Djahangir Mirza.
</item 29>

<item 30>
Shilveh-ye Olya
Shilveh-ye Olya (, also Romanized as Shīlveh-ye ‘Olyā; also known as Shelveh-ye ‘Olyā and Shīlveh-ye Bālā) is a village in Ojarud-e Sharqi Rural District, Muran
District, Germi County, Ardabil Province, Iran. At the 2006 census, its population was 268, in 52 families.
</item 30>

<item 31>
Khwaja Abdul Ghani
Khwaja Abdul Ghani was the second son of Khwaja Alimullah, who consolidated the Khwaja family estate to become the first Nawab of the family. He inherited the
estate from his father, which included the French "kuthi" at Kumartuli bought by Alimullah in 1830, the Shahbag garden bought by Alimullah from Griffith Cook, a
British Justice in 1840. His mother was Zinat Begum. Alimullah had 8 other wives and 15 other children.
</item 31>

<item 32>
Bahadur Shah Zafar
Mirza Abu Zafar Sirajuddin Muhammad Bahadur Shah Zafar (24 October 1775 -- 7 November 1862) was the last Mughal emperor. He was the second son of Akbar ll of
and became the successor to his father, Akbar II, upon his death on 28 September 1837. He was a nominal Emperor, as the Mughal Empire existed in name only and
his authority was limited only to the city of Delhi (Shahjahanabad). Following his involvement in the Indian Rebellion of 1857, the British exiled him to
Rangoon in British - controlled Burma, after convicting him on conspiracy charges.
</item 32>

<item 33>
The Prince of Egypt
Ofra Haza as Yocheved, the mother of Miriam and Aaron and birth mother of Moses. She also sang her character's number, ``Deliver Us '', in seventeen other
languages for the film's dubbing)
</item 33>

<item 34>
2011 Family Circle Cup – Doubles
Mirza and Vesnina reached the final, where they won against the American pair of Bethanie Mattek-Sands and Meghann Shaughnessy 6–4, 6–4.
</item 34>

<item 35>
Hamma Hammami
Hamma Hammami was born on 8 January 1952 in El Aroussa, Tunisia. He is married to the human rights lawyer Radhia Nasraoui. Together they have three daughters,
Nadia, Oussaïma and Sarah.
</item 35>

<item 36>
Dweezil Zappa
Dweezil Zappa was born in Los Angeles, California to Frank Zappa and Gail Zappa. He is the second of four siblings: his older sister, Moon, younger sister Diva
and younger brother Ahmet, and is the cousin of actress Lala Sloatman. Zappa's father was of Sicilian, Greek, Arab, and French descent, and his mother was of
French, Irish and mostly Danish ancestry.
</item 36>

<item 37>
Khasim Mirza
Born to an Indian father and a Filipina mother, Mirza played for the University of Santo Tomas Growling Tigers in the University Athletic Association of the
Philippines for three seasons (2007 to 2009). He then played for the Philippine Patriots in the Asean Basketball League from 2009 to 2010 before being drafted
16th overall in the second round of the 2010 PBA draft by PBA expansion team Meralco Bolts.
</item 37>

<item 38>
Umayyad Caliphate
Ali's son Hasan (the second Imam for the Shias), accepted Muawiyah as Caliph on the condition that he be just to the people and keep them safe and secure, and
that he not establish a dynasty to rule after his death. In spite of the latter condition, this marked the beginning of the Umayyad dynasty, with its capital in
Damascus.
</item 38>

<item 39>
Mirush
Mirush ("Blodsbånd") is a Norwegian movie from 2007 directed by Marius Holst. It tells the story of an Albanian boy, Mirush, who travels to Norway is search of
his father.
</item 39>

<item 40>
Mushkil
Mushkil (Urdu: , "lit." difficult) is an Urdu film which was released on 1995 across theaters in Pakistan. The film dealt with the issue of child-camel-jockeys
illegally trafficked from the third world into the numerous Arab countries. The super-hit film music was composed by Amjad Bobby. Hit tracks included "Dil Ho
Gaya Hai Tera Deewana" and "Mushkil Hai Bara Mushkil Hai".
</item 40>

<item 41>
Mohammad Ebrahimi
Mohammad Ebrahimi (born 1 November 1984) is an Iranian footballer who plays as a forward for Pars Jonoubi in the Persian Gulf Pro League
</item 41>

<item 42>
Khaled Al Zakiba
Khaled Al Zakiba is Qatari footballer who is a defender for Muaither . He is a member of the Qatar national football team.
</item 42>

<item 43>
Mahmoud Mirza
Mahmoud Mirza (9 October 1905 – 2 July 1988) Iranian prince of Qajar Dynasty, was the son of Mohammad Ali Shah Qajar.
</item 43>

<item 44>
Ali
While Sunnis consider Ali the fourth and final of the Rashidun (rightly guided) caliphs, Shia Muslims regard Ali as the first Imam after Muhammad due to their
interpretation of the events at Ghadir Khumm. Shia Muslims also believe that Ali and the other Shia Imams (all of whom are from the Ahl al-Bayt, Muhammad's
household) are the rightful successors to Muhammad. Ali has also received recognition from a variety of non-Muslim organizations, such as the United Nations and
the World Organization for Human Rights, for his governance and social justice.
</item 44>

<item 45>
Mirzəhaqverdili
Mirzəhaqverdili (also, Mirzaakhverdili and Mirza-Akhverdly) is a village and municipality in the Aghjabadi Rayon of Azerbaijan. It has a population of 466.
</item 45>

<item 46>
Ali Asghar Modir Roosta
Modir Roosta is a former member of Iran national football team. He was also a Futsal player and appeared for Iran national futsal team at the FIFA Futsal World
Cup 1992.
</item 46>

<item 47>
Xhelal Bey Zogu
Prince Xhelal Bey Zogu (14 May 1881 in Castle Burgajet, Ottoman Empire – 26 February 1944 in Turkey) was a son of Xhemal Pasha Zogu ( 1860–1911) and Melek Zogu
(1860–1884). As Xhemal's eldest son, Zogu was expected to be selected over his half-brother Zog of Albania to lead the family and to inherit his hereditary
responsibilities as Governor of Mati; however, for unknown reasons, he was passed over. Prince Xhelal's "Bey" title derives from the Turkish title applied to
leaders or rulers during the Ottoman Empire with variations including Beyg, Begum, Bygjymi.
</item 47>

<item 48>
Roza Eskenazi
Eskenazi was born Sarah Skinazi to an impoverished Sephardic Jewish family in Istanbul, in the Constantinople Vilayet of the Ottoman Empire. Throughout her
career she hid her real date of birth, and claimed to have been born in 1910. In fact, she was at least a decade older, and was likely born sometime between
1895 and 1897. Her father, Avram Skinazi, was a rag dealer. In addition to Roza, he and his wife Flora had two sons, Nisim, the eldest, and Sami.
</item 48>

<item 49>
Mahmoud Karim
Mahmoud el Karim (1916–1999) was a squash player from Egypt. He won the British Open men's title four consecutive times from 1947–1950.
</item 49>

<item 50>
Sultan bin Saud
Sultan bin Saud bin Abdulaziz Al-Saud is the son of King Saud and the grandson of King Abdulaziz the first monarch of Saudi Arabia. His mother was Munirah Al
Haboot Al Mutairi. He is the brother of Prince Abdulrahman bin Saud, the godfather of Al-Nasr, and the uncle of Prince Faisal bin Abdulrahman Al Saud and Mamdoh
bin Abdulrahman bin Saud, two of Al-Nasr presidents.
</item 50>
=== END ITEM id=d0b8c9c9d45e5d45 ===

=== ITEM id=a15db28d2519100a ===
Gold sentences and facts:
Sentence 0: Carver was born in Clatskanie, Oregon, a mill town on the Columbia River, and grew up in Yakima, Washington, the son of Ella Beatrice (née Casey) and Clevie Raymond Carver. His father, a sawmill worker from Arkansas, was a fisherman and heavy drinker. Carver's mother worked on and off as a waitress and a retail clerk. His brother, James Franklin Carver, was born in 1943.
  Fact 0.0: Carver was born in Clatskanie, Oregon.
  Fact 0.1: Clatskanie, Oregon is a mill town on the Columbia River.
  Fact 0.2: Carver grew up in Yakima, Washington.
  Fact 0.3: Carver is the son of Ella Beatrice (née Casey) and Clevie Raymond Carver.
  Fact 0.4: Carver's father was a sawmill worker from Arkansas.
  Fact 0.5: Carver's father was a fisherman.
  Fact 0.6: Carver's father was a heavy drinker.
  Fact 0.7: Carver's mother worked on and off as a waitress.
  Fact 0.8: Carver's mother worked on and off as a retail clerk.
  Fact 0.9: Carver's brother, James Franklin Carver, was born in 1943.
Sentence 1: Elephant is a collection of short stories by American writer Raymond Carver published in Great Britain, 1988. The stories in the collection were first published in the United States in "Where I'm Calling From: New & Selected Stories" (1988).
  Fact 1.0: Elephant is a collection of short stories by American writer Raymond Carver.
  Fact 1.1: Elephant was published in Great Britain in 1988.
  Fact 1.2: The stories in Elephant were first published in the United States in 'Where I'm Calling From: New & Selected Stories' (1988).

Retrieved items:
<item 1>
Erewhon Revisited
Erewhon Revisited Twenty Years Later, Both by the Original Discoverer of the Country and by His Son (1901) is a satirical novel by Samuel Butler, forming a
belated sequel to his "Erewhon" (1872). "The Cambridge History of English and American Literature" judges that it "has less of the free imaginative play of its
predecessor…but, in sharp brilliance of wit and criticism, in intellectual unity and coherence, it surpasses "Erewhon"".
</item 1>

<item 2>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 2>

<item 3>
Alexandria Bucephalous
Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the
Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus
had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards,
suggesting it was intended as a center of commerce.
</item 3>

<item 4>
Douglas Fairbairn
Born Douglas Behl in Elmira, New York, to Jean Melissa "Missy" (née Fairbairn) and Martin E. Behl. His father was born in Westphalen, Germany, and came to
America as a toddler. His mother was born in Huntsville, Ontario, Canada. His parents moved around a lot, married in Cleveland, Ohio in 1918, they lived in
Pennsylvania, New York, and New Jersey. His parents got a divorce when he was a child and he never saw his father again. (His father moved back to New York City
and later died in Santa Barbara, California in 1967.) His mother later remarried, to Wesley Hibbard Bunce, and they moved to Coconut Grove, Florida in 1938.
After going by Douglas Bunce for a time, although not officially, he legally changed his last name to his mother's maiden name in 1955.
</item 4>

<item 5>
The Wreck of the Zanzibar
The Wreck Of The Zanzibar is a children's novel by Michael Morpurgo. It was first published in Great Britain by William Heinemann Publishers in 1995. The book
won the Whitbread Children's Book Award in 1995.
</item 5>

<item 6>
A Lion Among Men
A Lion Among Men is the third novel in Gregory Maguire's "The Wicked Years" and was released in the UK on October 2, 2008, October 8 in the US, and on October
14, 2008 in the rest of Europe.
</item 6>

<item 7>
Christopher Robin Milne
Christopher Robin Milne (21 August 1920 – 20 April 1996) was an English bookseller and the only son of author A. A. Milne. As a child, he was the basis of the
character Christopher Robin in his father's Winnie-the-Pooh stories and in two books of poems.
</item 7>

<item 8>
The Black Mask
The Black Mask (published in some countries as Raffles: Further Adventures of the Amateur Cracksman) is the second collection of stories written by Ernest
William Hornung in the A. J. Raffles series concerning a gentleman thief in late Victorian London. It was first published in 1901.
</item 8>

<item 9>
Emmi Pikler
Pikler's third teacher was her own husband, a mathematician and educator through whose experiences she was confirmed in its development physiological
considerations. They decided together, at the birth of her first child, to allow the child freedom of movement and to await her development patiently. At first
they lived in Trieste and later in Budapest. In 1935 Pikler qualified as a pediatrician in Hungary. Their goal was to promote the healthy development of the
child. From the experience with her daughter, she knew that a child must not be stimulated to movement and to games and that every detail in dealing with the
child and their environment is important. Pikler wrote and gave lectures about the care and upbringing of infants and young children. She published her first
book for parents in 1940 and it went through several editions in Hungary and other countries. The ten years that she worked as a family doctor were difficult
for them not only because the family was Jewish, but also because her husband was in prison for political reasons from 1936 to 1945. With the help of the
parents of the children she cared for, she and her family survived the persecution of Jews during World War II.
</item 9>

<item 10>
Lord of the Nutcracker Men
Lord of the Nutcracker Men is a novel by Canadian author Iain Lawrence that takes place in England during the first year of World War I. The book was first
published in October 2001 by the Delacorte Press, and it was later reprinted in May 2003 by Dell-Laurel Leaf, an imprint of a division of Random House, Inc. The
book has become a bestseller, and is included in the required reading lists of many American high schools.
</item 10>

<item 11>
Where the Heart Is (2000 film)
After... 17 - year - old and seven months pregnant Novalee Nation (Natalie Portman) is abandoned by boyfriend Willy Jack Pickens (Dylan Bruno) at the local
Walmart in Sequoyah when she uses the restroom and buys new shoes, she meets Thelma ``Sister ''Husband (Stockard Channing) who presents her with a buckeye tree,
and Moses Whitecotton (Keith David), a local photographer who advises her to give her baby a strong name. A sickly and homeless Novalee is forced to live in the
Walmart, undetected. Novalee is also acquainted with surly librarian Forney Hull (James Frain) who looks after his alcoholic sister Mary Elizabeth (Margaret
Hoard). During a thunderstorm Novalee, alone at Walmart, goes into labor. Forney, who is now in awe of Novalee, smashes through the Walmart window to help
deliver her child whom she names Americus. Novalee instantly becomes a media darling, and in hospital is befriended by Nurse Lexie Coop (Ashley Judd).
</item 11>

<item 12>
Seventeen (Tarkington novel)
Seventeen: A Tale of Youth and Summer Time and the Baxter Family Especially William is a humorous novel by Booth Tarkington that gently satirizes first love, in
the person of a callow 17-year-old, William Sylvanus Baxter. "Seventeen" takes place in a small city in the Midwestern United States shortly before World War I.
It was published as sketches in the "Metropolitan Magazine" in 1914, and collected in a single volume in 1916, when it was the bestselling novel in the United
States.
</item 12>

<item 13>
Lakshminath Bezbaroa
Lakshminath Bezbaroa has however confirmed in his auto-biography that he was born in the autumn on a full-moon night, on which ""Lakhmi Puja"" ( A Hindu
festival of worship of Goddess Lakhmi) is celebrated in India, and to mark the coincidence, he was named by his parents as ""Lakshminath"" ( A name for Vishnu,
the Hindu God and husband of Goddess Lakhmi). This autumn-festival celebrated in the full-moon of Ashvin usually falls in the month of October in any year. As
per a NASA web-site data, there was only one full-moon day in the month of November 1868 and that was on 30th but that was not the day of celebration of
"Lakshmi puja" in that year. Presently, the Assam Sahitya Sabha has settled on a date "14th October,1864", that was a full-moon night of Lakshmi Puja in
India,for his date of birth.
</item 13>

<item 14>
To Kill a Mockingbird
Born in 1926, Harper Lee grew up in the Southern town of Monroeville, Alabama, where she became close friends with soon-to-be famous writer Truman Capote. She
attended Huntingdon College in Montgomery (1944–45), and then studied law at the University of Alabama (1945–49). While attending college, she wrote for campus
literary magazines: Huntress at Huntingdon and the humor magazine Rammer Jammer at the University of Alabama. At both colleges, she wrote short stories and
other works about racial injustice, a rarely mentioned topic on such campuses at the time. In 1950, Lee moved to New York City, where she worked as a
reservation clerk for British Overseas Airways Corporation; there, she began writing a collection of essays and short stories about people in Monroeville.
Hoping to be published, Lee presented her writing in 1957 to a literary agent recommended by Capote. An editor at J. B. Lippincott , who bought the manuscript,
advised her to quit the airline and concentrate on writing. Donations from friends allowed her to write uninterrupted for a year.
</item 14>

<item 15>
Demon Thief
Demon Thief is a book in Darren Shan's "Demonata" series. Though it is the second book in the series, it is a prequel to "Lord Loss", the first book in the
series. The protagonist is also different from that of the first book. The narrator here is a new character called Kernel Fleck, as opposed to Grubbs Grady, the
protagonist of the first book. Demon Thief takes place about thirty years before "Lord Loss" so most of the characters from the first book did not appear,
though a few did. It was also actually the sixth book of the Demonata to be written, although it was the second released.
</item 15>

<item 16>
Harare North
After a decade of emigration, Zimbabweans now refer to London as Harare North. The novel being political, the title alludes to
</item 16>

<item 17>
The Man-Eater
The Man-Eater is a short adventure novel by American writer Edgar Rice Burroughs, written in May 1915, originally as a movie treatment. His working title for
the piece was Ben, King of Beasts. "The Man-Eater" is one of Burrough's rarer works. It was first published as a serial in the "New York Evening World"
newspaper under the present title from November 15–20, 1915, but did not appear in book form in Burroughs' lifetime. The first book edition was issued by Lloyd
Arthur Eshbach's "Fantasy Press" fanzine in 1955; it then appeared in the collection "Beyond Thirty and The Man-Eater", published by Science-Fiction & Fantasy
Publications in 1957. It was reprinted in paperback (without the hyphen in the title) as "The Man Eater: Ben, King of Beasts" by Fantasy House in 1974.
</item 17>

<item 18>
Clifford the Big Red Dog (TV series)
The TV series takes place in the fictional island of Birdwell Island, where Clifford lives. The name is inspired by Norman Bridwell, the author of the books,
but is spelled different. It is in Vermont.
</item 18>

<item 19>
The Apple Dumpling Gang
The Apple Dumpling Gang is a 1971 novel by Jack Bickham, about a group of orphaned children during the California gold rush. They encounter a gambler who
reluctantly helps them, as well as a pair of hapless robbers who are after the gold the children have found.
</item 19>

<item 20>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 20>

<item 21>
A Prisoner of Birth
A Prisoner of Birth is a mystery novel by English author Jeffrey Archer, first published on 6 March 2008 by Macmillan. This book is a contemporary retelling of
Dumas's "The Count of Monte Cristo". The novel saw Archer return to the first place in the fiction best-seller list for the first time in a decade.
</item 21>

<item 22>
David Belbin
He was born in Sheffield, Yorkshire and has lived in Nottingham since attending the University of Nottingham where he earned a degree in English Literature and
American Studies. After university, he taught English and Media Studies in Nottingham before becoming a full-time writer in 1994. Since 2002, he has worked
part-time at Nottingham Trent University, where he teaches Creative Writing.
</item 22>

<item 23>
I Know Why the Caged Bird Sings
I Know Why the Caged Bird Sings is a 1969 autobiography about the early years of American writer and poet Maya Angelou. The first in a seven - volume series, it
is a coming - of - age story that illustrates how strength of character and a love of literature can help overcome racism and trauma. The book begins when three
- year - old Maya and her older brother are sent to Stamps, Arkansas, to live with their grandmother and ends when Maya becomes a mother at the age of 16. In
the course of Caged Bird, Maya transforms from a victim of racism with an inferiority complex into a self - possessed, dignified young woman capable of
responding to prejudice.
</item 23>

<item 24>
The Vet's Daughter
"The Vet's Daughter" is the fictional tale of Alice Rowlands, the daughter of a South London veterinarian in the Edwardian era. Alice's father is a bully who
rules their repressed house through terror. Alice's frail mother dies and is swiftly replaced in the family home by her father's brash and sexually savvy new
girlfriend. The confusion and abuse heaped on Alice combined with her ultimate optimism lead to her discovering her own occult powers, with disastrous results.
The quality of the writing and of that "innocent eye which observes with childlike simplicity the most fantastic or the most ominous occurrence" was praised by
Graham Greene.
</item 24>

<item 25>
Dumbo
BULLET::::- Verna Felton as Elephant Matriarch, the well-meaning but pompous leader of the elephants who is initially cold toward Dumbo. Felton also voices Mrs.
Jumbo, Dumbo's mother, who speaks only once in the film to give Dumbo's name.
</item 25>

<item 26>
Lord Loss
Lord Loss is the first novel in the "Demonata" series written by best-selling teenage horror author Darren Shan. It was originally published in the UK on 6 June
2005. Soon after, it appeared in Japan and America, where Shan's previous series, The Saga of Darren Shan, had sold millions. The novel is set in Ireland and is
told in present tense first person through Grubbs Grady, a child whose family are all chess players.
</item 26>

<item 27>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 27>

<item 28>
North African elephant
The North African elephant ("Loxodonta africana pharaohensis") was a subspecies of the African bush elephant ("Loxodonta africana"), or possibly a separate
elephant species, that existed in North Africa, north of the Sahara, until becoming extinct in Roman times. These were the famous war elephants used by Carthage
in the Punic Wars, their conflict with the Roman Republic. Although the subspecies has been formally described, it has not been widely recognized by
taxonomists. Other names for this animal include the "North African forest elephant", "Carthaginian elephant", and "Atlas elephant". Originally, its natural
range probably extended across North Africa and down to the present Sudanese and Eritrean coasts.
</item 28>

<item 29>
Oodgeroo Noonuccal
She wrote many books, beginning with We Are Going (1964), the first book to be published by an Aboriginal woman. The title poem concludes:
</item 29>

<item 30>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 30>

<item 31>
Pig Island (novel)
Pig Island is a novel by British writer Mo Hayder, first published in 2006. The novel is nominally a thriller which mixes elements of the detective novel with
more overt horror influences. It reached number 8 on the "Sunday Times" bestseller lists, the author's highest position to date.
</item 31>

<item 32>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 32>

<item 33>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 33>

<item 34>
Pierre-Charles Bridan
Pierre-Charles Bridan was a pupil of his father, the sculptor Charles-Antoine Bridan. He attended the Académie royale de peinture et de sculpture where he won
the Prix de Rome in 1791. Around 1812, he participated in the project to design of the Elephant of the Bastille. Bridan completed the plaster full-scale model
of the elephant in 1814.
</item 34>

<item 35>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 35>

<item 36>
Elephant Butte, New Mexico
Elephant Butte is a city in Sierra County, New Mexico, United States, near Elephant Butte Reservoir and State Park. The population was 1,390 at the 2000 census.
</item 36>

<item 37>
Born a Lion
Born A Lion is the debut album by Canadian rock band Danko Jones. The album debuted at #51 on the Canadian Albums Chart.
</item 37>

<item 38>
Eugene Paul Nassar
Eugene Paul Nassar (20 June 1935 - 7 April 2017), was Professor of English Emeritus of Utica College, Utica, New York, the author of several books of literary
criticism in the close analysis tradition of his teachers, John Crowe Ransom at Kenyon College, Christopher Ricks at Oxford University, Arthur Mizener of
Cornell University, and his critical model and mentor, Cleanth Brooks. He wrote long studies of the figural images in Wallace Stevens, the lyric passages in The
Cantos of Ezra Pound, and of Hart Crane’s The Bridge, along with numerous essays in criticism of poems, drama and fiction. He also edited an anthology of the
illustrations to Dante’s “Inferno,” various essays in sociological criticism, essays and reviews in many journals, and several books. He held the Rhodes
Scholarship and a Fellowship from the National Endowment for the Humanities. Professor Nassar wrote a memoir of growing up in a Lebanese Christian family in the
Italian-American neighborhood of East Utica, NY, entitled "Wind of the Land". Dr. Nassar was founder and former Director of the Ethnic Heritage Studies Center
at Utica College.
</item 38>

<item 39>
Abul-Abbas
Abul-Abbas was an Asian elephant given to Carolingian emperor Charlemagne by the Abbasid caliph Harun al-Rashid. The elephant's name and events from his life
are recorded in the Carolingian "Annales regni Francorum," and he is mentioned in Einhard's "Vita Karoli Magni". However, no references to the gift or to
interactions with Charlemagne have been found in Abbasid records.
</item 39>

<item 40>
Paddington (film)
Paddington is a 2014 live - action animated comedy film written and directed by Paul King from a story by King and Hamish McColl and produced by David Heyman.
Based on the stories of the character Paddington Bear created by Michael Bond, the film stars Ben Whishaw as the voice of the title character, with Hugh
Bonneville, Sally Hawkins, Julie Walters, Jim Broadbent, Peter Capaldi, and Nicole Kidman in live - action roles. The film tells the story of the eponymous
character Paddington, an anthropomorphic bear who migrates from the jungles of Peru to the streets of London, where he is adopted by the Brown family. Kidman
plays the role of a taxidermist, who attempts to add him to her collection.
</item 40>

<item 41>
The Dream Life of Balso Snell
The Dream Life of Balso Snell is a 1931 novel by American author Nathanael West. West's first novel, it presents a young man's immature and cynical search for
meaning in a series of dreamlike encounters inside the entrails of the Trojan Horse.
</item 41>

<item 42>
The Ugly Duckling
``The Ugly Duckling ''(Danish: Den grimme ælling) is a literary fairy tale by Danish poet and author Hans Christian Andersen (1805 -- 1875). The story tells of
a homely little bird born in a barnyard who suffers abuse from the others around him until, much to his delight (and to the surprise of others), he matures into
a beautiful swan, the most beautiful bird of all. The story is beloved around the world as a tale about personal transformation for the better.`` The Ugly
Duckling'' was first published 11 November 1843, with three other tales by Andersen in Copenhagen, Denmark to great critical acclaim. The tale has been adapted
to various media including opera, musical, and animated film. The tale is completely Andersen's invention and owes no debt to fairy tales or folklore.
</item 42>

<item 43>
North African elephant
The North African elephant (Loxodonta africana pharaoensis) was a subspecies of the African bush elephant (Loxodonta africana), or possibly a separate elephant
species, that existed in North Africa north of the Sahara until becoming extinct in Roman times. These were the famous war elephants used by Carthage in the
Punic Wars, their conflict with the Roman Republic. Although the subspecies has been formally described, it has not been widely recognized by taxonomists. Other
names for this animal include the North African forest elephant, Carthaginian elephant, and Atlas elephant. Originally, its natural range probably extended
across North Africa and down to the present Sudanese and Eritrean coasts.
</item 43>

<item 44>
Up the Elephant and Round the Castle
Up the Elephant and Round the Castle is a British television sitcom, which aired from 1983 to 1985, and was produced by Thames Television for the ITV network.
Starring comedian Jim Davidson, who played the role of Jim London, the show spawned a sequel, "Home James!", which was also made by Thames. "Home James" ran
from 1987 to 1990. "Up the Elephant and Round the Castle" also gave early exposure to Anita Dobson.
</item 44>

<item 45>
Eritrea
It is estimated that there are around 100 elephants left in Eritrea, the most northerly of East Africa's elephants. The endangered African wild dog (Lycaon
pictus) was previously found in Eritrea, but is now deemed extirpated from the entire country. In Gash Barka, deadly snakes like saw-scaled viper are common.
Puff adder and red spitting cobra are widespread and can be found even in the highlands.In the coastal areas marine species that are common include dolphin,
dugong, whale shark, turtles, marlin/swordfish, and manta ray.
</item 45>

<item 46>
The Bone People
The Bone People (styled by the writer and in some editions as the bone people) is a Booker Prize-winning 1984 novel by New Zealand writer Keri Hulme.
</item 46>

<item 47>
Eritrea
Lions are said to inhabit the mountains of the Gash-Barka Region. There is also a small population of elephants that roam in some parts of the country. Dik-diks
can also be found in many areas. The endangered African wild ass can be seen in Denakalia Region. Other local wildlife include bushbucks, duikers, greater
kudus, klipspringers, African leopards, oryxs and crocodiles., The spotted hyena is widespread and fairly common. Between 1955 and 2001 there were no reported
sightings of elephant herds, and they are thought to have fallen victim to the war of independence. In December 2001 a herd of about 30, including 10 juveniles,
was observed in the vicinity of the Gash River. The elephants seemed to have formed a symbiotic relationship with olive baboons, with the baboons using the
water holes dug by the elephants, while the elephants use the tree-top baboons as an early warning system.
</item 47>

<item 48>
Elephant (stories)
Elephant is a collection of short stories by American writer Raymond Carver published in Great Britain, 1988. The stories in the collection were first published
in the United States in "Where I'm Calling From: New & Selected Stories" (1988).
</item 48>

<item 49>
Animal's People
"Try to imagine for a moment what it must be like to be the people of Bhopal who have lived for twenty plus years watching family and friends die, descend into
madness or give birth to stillborn babies. "Animal's People", the latest offering from Indian author Indra Sinha available from Simon & Schuster Canada, does
just that."
</item 49>

<item 50>
Imperial Palace (novel)
Published in 1930, the year before Bennett's death, the novel follows the daily workings of a hotel modelled on the Savoy Hotel in London. The central
character, Evelyn Orcham, is the director of the hotel.
</item 50>
=== END ITEM id=a15db28d2519100a ===
