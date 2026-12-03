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

=== ITEM id=1ce700bb01eab36c ===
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
Dana MacDuff
He was born in Pasadena, California, to the actor Tyler MacDuff and the former Beverlie May Anderson (born 1930), who divorced in 1961. He is named for his
father's close friend, the actor Dana Andrews. He graduated in 1974 from Blair International Baccalaureate School in Pasadena. Like his father, Dana MacDuff
served in the United States Navy, having been on active duty from 1974–1977. He then worked as a page at the American Broadcasting Company. After working in
features for a time, he accepted a position as a floor and stage manager with the BBC in Belfast, Northern Ireland. He returned to Hollywood in 1995 to produce
films.
</item 1>

<item 2>
Shaker Mahmoud
Shaker Mahmoud Hamza (born 5 May 1960) is an Iraqi football midfielder who played for Iraq in the 1986 FIFA World Cup. He also played for Al-Shabab.
</item 2>

<item 3>
Ali
Ali was born inside the sacred sanctuary of the Kaaba in Mecca, the holiest place in Islam, to Abu Talib and Fatimah bint Asad. He was the first male who
accepted Islam, and, according to some authors, the first Muslim. Ali protected Muhammad from an early age and took part in almost all the battles fought by the
nascent Muslim community. After migrating to Medina, he married Muhammad's daughter Fatimah. He was appointed caliph by Muhammad's companions in 656, after
Caliph Uthman ibn Affan was assassinated. Ali's reign saw civil wars and in 661, he was attacked and assassinated by a Kharijite while praying in the Great
Mosque of Kufa, being martyred two days later.Ali is important to both Shias and Sunnis, politically and spiritually. The numerous biographical sources about
Ali are often biased according to sectarian lines, but they agree that he was a pious Muslim, devoted to the cause of Islam and a just ruler in accordance with
the Qur'an and the Sunnah.
</item 3>

<item 4>
Umayyad Caliphate
Ali was assassinated in 661 by a Kharijite partisan. Six months later in the same year, in the interest of peace, Hasan ibn Ali, highly regarded for his wisdom
and as a peacemaker, and the Second Imam for the Shias, and the grandson of Muhammad, made a peace treaty with Muawiyah I. In the Hasan-Muawiya treaty, Hasan
ibn Ali handed over power to Muawiya on the condition that he be just to the people and keep them safe and secure, and after his death he not establish a
dynasty. This brought to an end the era of the Rightly Guided Caliphs for the Sunnis, and Hasan ibn Ali was also the last Imam for the Shias to be a Caliph.
Following this, Mu'awiyah broke the conditions of the agreement and began the Umayyad dynasty, with its capital in Damascus.
</item 4>

<item 5>
Khair Bakhsh Marri
Khair Bakhsh Marri had received his early education in Kohlu and higher education from Aitchison College, Lahore. Khair Bakhsh Marri had six sons — Balach
Marri, Changez Marri, Hyrbyair Marri, Ghazan Marri, Hamza Marri and Mehran Marri.
</item 5>

<item 6>
Xhelal Bey Zogu
Prince Xhelal Bey Zogu (14 May 1881 in Castle Burgajet, Ottoman Empire – 26 February 1944 in Turkey) was a son of Xhemal Pasha Zogu ( 1860–1911) and Melek Zogu
(1860–1884). As Xhemal's eldest son, Zogu was expected to be selected over his half-brother Zog of Albania to lead the family and to inherit his hereditary
responsibilities as Governor of Mati; however, for unknown reasons, he was passed over. Prince Xhelal's "Bey" title derives from the Turkish title applied to
leaders or rulers during the Ottoman Empire with variations including Beyg, Begum, Bygjymi.
</item 6>

<item 7>
The Prince of Egypt
Ofra Haza as Yocheved, the mother of Miriam and Aaron and birth mother of Moses. She also sang her character's number, ``Deliver Us '', in seventeen other
languages for the film's dubbing)
</item 7>

<item 8>
Shilveh-ye Olya
Shilveh-ye Olya (, also Romanized as Shīlveh-ye ‘Olyā; also known as Shelveh-ye ‘Olyā and Shīlveh-ye Bālā) is a village in Ojarud-e Sharqi Rural District, Muran
District, Germi County, Ardabil Province, Iran. At the 2006 census, its population was 268, in 52 families.
</item 8>

<item 9>
Amanollah Khan Zia' os-Soltan
Amanollah Khan Zia' os-Soltan (also Amanollah Khan Donboli "Nazer ol-Ayaleh" "Zia' os-Soltan") was an Iranian aristocrat and politician at Qajar court during
the time of Mozaffar ad-Din Shah, Mohammad Ali Shah and Ahmad Shah Qajar and hero of the Persian Constitutional Revolution.
</item 9>

<item 10>
Ribal al-Assad
Ribal al-Assad was born in Damascus, the 13th of 16 siblings. He is the son of Rifaat al-Assad and his third wife Line Al-Khayer, sister in law of the late
Saudi king Abdullah bin Abdulaziz, and is thus a member of the al-Assad family. His father, Rifaat al-Assad, a younger brother of the late President Hafez
Al-Assad, was a powerful security chief and commander of the Defense Companies, who was responsible for the 1982 Hama massacre. After attempting a coup d'état,
he and his family went into exile in France, then the UK. Ribal, at the age of 9, and his family then moved to Paris, where he continued to live until the age
of 16. At the age of 16, Ribal al-Assad began High School in New York and Houston, before attending university in Boston.
</item 10>

<item 11>
Mahmoud Shakibi
Mahmoud Shakibi (born 1922 in Tehran, Iran) is a retired Iranian football player who played for Iran national football team and Shahin F.C. in the 1940s &
1950s.
</item 11>

<item 12>
Pir Syed Muhammad Binyamin Rizvi
Pir Syed Muhammad Binyamin Rizvi (Urdu: پیر سید محمد بنیامین رضوی)date of Birth 15 Aug 1959 date of Death 24 June 2004) was a Pakistani politician. He was the
oldest son of Pir Syed Mohammad Yaqoob Shah (a famous spiritual and religious scholar, and member of provincial assembly who died on 31 August 1991). On 24 June
2004 he was brutally murdered in Lahore near his House. He is buried next to his father late Pir Syed Mohammad Yaqoob Shah in his home town Phalia.
</item 12>

<item 13>
Patrick Mahomes
Patrick Lavon Mahomes II (born September 17, 1995) is an American football quarterback for the Kansas City Chiefs of the National Football League (NFL). He
played college football at Texas Tech, and was drafted by the Chiefs with the tenth overall pick in the 2017 NFL Draft. Mahomes is the son of former MLB pitcher
Pat Mahomes.
</item 13>

<item 14>
Khosrow Mirza
Prince Khosrow Mirza (1811–1883), Persian Prince of Qajar Dynasty, was the 7th son of Abbas Mirza and brother of Djahangir Mirza.
</item 14>

<item 15>
Sarkis Diranian
Sarkis Diranian (; 1854 in Constantinople, now Istanbul, Ottoman Empire - 1938 in Paris, France ) was an Armenian orientalist painter. Originally from the
Ottoman Empire, he was established for many years in Paris.
</item 15>

<item 16>
The Jacksons: An American Dream
Lawrence Hilton - Jacobs - Joseph Jackson Angela Bassett - Katherine Jackson Holly Robinson Peete - Diana Ross Margaret Avery - Martha Scruse Billy Dee Williams
- Berry Gordy Vanessa Williams - Suzanne de Passe Wylie Draper - Michael Jackson Abolade David Olatunde - Michael Jackson (baby) Alex Burrall - Michael Jackson
(ages 6 -- 8) Jason Weaver - Michael Jackson (ages 9 -- 14) Colin Steele - Jermaine Jackson Jermaine Jackson II - Jermaine Jackson (ages 10 -- 17) Terrence
Howard - Jackie Jackson Bumper Robinson - Jackie Jackson (ages 12 -- 16) Monica Calhoun - Rebbie Jackson Ebonie Smith - La Toya Jackson Kelli Martin - La Toya
Jackson (ages 8 -- 10) Angel Vargas - Tito Jackson Shakiem Jamar Evans - Tito Jackson (ages 11 -- 15) Maya Nicole Johnson - Janet Jackson Monica Allison - Hazel
Gordy Robert Redcross - Randy Jackson Nicolas Phillips - Randy Jackson (age 7 - 9) Marcus Maurice - Marlon Jackson Floyd Myers, Jr.
</item 16>

<item 17>
Dweezil Zappa
Dweezil Zappa was born in Los Angeles, California to Frank Zappa and Gail Zappa. He is the second of four siblings: his older sister, Moon, younger sister Diva
and younger brother Ahmet, and is the cousin of actress Lala Sloatman. Zappa's father was of Sicilian, Greek, Arab, and French descent, and his mother was of
French, Irish and mostly Danish ancestry.
</item 17>

<item 18>
Mirush
Mirush ("Blodsbånd") is a Norwegian movie from 2007 directed by Marius Holst. It tells the story of an Albanian boy, Mirush, who travels to Norway is search of
his father.
</item 18>

<item 19>
Zulfadhli Mohamed
Zulfadhli Bin Mohamed (born 12 April 1992) is a Malaysian footballer who plays as a goalkeeper for Malaysian club MISC-MIFA.
</item 19>

<item 20>
Khwaja Abdul Ghani
Khwaja Abdul Ghani was the second son of Khwaja Alimullah, who consolidated the Khwaja family estate to become the first Nawab of the family. He inherited the
estate from his father, which included the French "kuthi" at Kumartuli bought by Alimullah in 1830, the Shahbag garden bought by Alimullah from Griffith Cook, a
British Justice in 1840. His mother was Zinat Begum. Alimullah had 8 other wives and 15 other children.
</item 20>

<item 21>
Consort Dowager Zhao
Very little is known about the future Consort Dowager Zhao's background. It is known that she was considered very beautiful and was favored by Liu Yan. In 920,
she gave birth to his third son Liu Hongdu — who would effectively become his oldest son since Liu Hongdu's older brothers Liu Yaoshu (劉耀樞) and Liu Guitu (劉龜圖)
would both die early. During Liu Yan's "Dayou" era (928-942), she would receive the imperial consort title "Zhaoyi" (昭儀).
</item 21>

<item 22>
Diana Bracho
Diana Bracho is the daughter of actor/director Julio Bracho, the niece of actress Andrea Palma and the aunt of actor Julio Bracho (named after his grandfather).
She married Dr. Felipe Bracho, a university professor. They have a daughter, Andrea. She married, secondly, to Rafael Cortes, an artist, designer and painter.
He died in March 2011.
</item 22>

<item 23>
Umayyad Caliphate
Ali's son Hasan (the second Imam for the Shias), accepted Muawiyah as Caliph on the condition that he be just to the people and keep them safe and secure, and
that he not establish a dynasty to rule after his death. In spite of the latter condition, this marked the beginning of the Umayyad dynasty, with its capital in
Damascus.
</item 23>

<item 24>
Azerbaijan People's Government
This militia started a bloodless coup on November 18, 1945 and by November 21, 1945 they had captured all remaining government posts in the province, and
Iranian Azerbaijan "became an autonomous republic under the direction of a 39-member national executive committee".  The reality of the power seems to have been
exercised by Mohammed Biriya, the Minister of Propaganda and head of the local secret police.At the same time, the US was steadily increasing its military
assistance to the Iranian government. Under pressure by the Western powers, the Soviet Union revoked its support of the newly created state and the Iranian
military succeeded in re-establishing Iranian rule in November 1946. According to Tadeusz Swietochowski:
</item 24>

<item 25>
Mirzəhaqverdili
Mirzəhaqverdili (also, Mirzaakhverdili and Mirza-Akhverdly) is a village and municipality in the Aghjabadi Rayon of Azerbaijan. It has a population of 466.
</item 25>

<item 26>
Dimitar Zograf
Born in Samokov to the family of Hristo Dimitrov, the founder of the Samokov iconographic school, Dimitar was the elder brother of the better-known painter
Zahari Zograf. Dimitar was taught iconography by his father in his workshop and by his father's death in 1819 he was already an accomplished painter, taking the
leadership of his father's workshop and often working for the same monasteries and architects as his father.
</item 26>

<item 27>
Mirza Mehdy Ispahani
Mirza Mehdy Ispahani (also known as Sadri Ispahani) (1923–2004), son of Mirza Ahmad Ispahani, was Chairman of M.M. Ispahani from 1949 till 2004. Mirza Ali
Behrouze Ispahani, son of Mirza Mehdy Ispahani was elected as the Chairman of M.M. Ispahani in 2004.
</item 27>

<item 28>
Saad bin Laden
Sa'ad bin Osama bin Muhammad bin 'Awad bin Laden (; 1979 - 2009), better known as Saad bin Laden, was one of Osama bin Laden's sons. He continued in his
father's footsteps by being active in Al Qaeda, and was being groomed to be his heir apparent. He was killed in an American drone strike in 2009.
</item 28>

<item 29>
Son of India (1962 film)
Son of India is a Bollywood film of 1962. The film was written and directed by the leading Director of those days- Mehboob Khan. The film had the leading cast
including Kamaljit, Simi Garewal, Sajid Khan, Jayant and Kumkum. The music of this film is by Naushad and the lyrics by Shakeel Badayuni. The movie is still
remembered for its melodious music even after such a long span of time. One of the patriotic songs especially for the children- "Nanha Munna Rahi Hoon Desh Ka
Sipahi Hoon" became quite popular. The film was a box office bomb.
</item 29>

<item 30>
Noora
"Noora (The Kiss of Life)" is the first fiction film directed by Mahmoud Shoolizadeh, it has participated in major international film festivals and has won many
awards.
</item 30>

<item 31>
Seo Shin-ae
Seo Shin-ae (born October 20, 1998) is a South Korean actress. She made her entertainment debut in 2004 in a commercial for Seoul Milk. Seo then became known as
a child actress, notably in the film "Meet Mr. Daddy" (2007), and the television dramas "Thank You" (2007), "" (2010), and "The Queen's Classroom" (2013).
</item 31>

<item 32>
Xiao Liwu
Xiao Liwu is the sixth cub born to his mother Bai Yun, and the fifth for his father Gao Gao. He has one half-sister, Hua Mei, through Bai Yun. He also has two
full brothers, Mei Sheng and Yun Zi, and two full sisters, Su Lin and Zhen Zhen. Like his full siblings, he was conceived via natural mating.
</item 32>

<item 33>
David Rabeeya
David Rabeeya is an Iraqi Jew born in Baghdad, Iraq. He and his family later moved to Israel in about 1951. In about 1970, he moved to the United States. Over
the years, Dr. Rabeeya has taught countless students, in all schooling environments-high school, university, and elementary school. He has grown to accept all
different cultures and religions over his lifetime, as an Arab Jew. A prolific author, Dr. Rabeeya has written many books on many subjects, but they tend to
focus on the Middle East and the relationship between Jews and other groups. He currently works as a teacher for Middle and High School students.
</item 33>

<item 34>
Marilou Berry
Marilou Berry is the daughter of filmmaker Josiane Balasko (née Balašković) and sculptor Philippe Berry (né Benguigui), and the niece of actor Richard Berry.
Her mother is of Croatian descent, whereas her father is of Maghrebi Jewish descent. Uninterested in school studies, she left high school and enrolled at the
Conservatoire de Paris.
</item 34>

<item 35>
Sheikh Mukhtar Mohamed Hussein
Sheikh Mukhtar Mohamed Hussein (, ‎; 1912 – June 12, 2012) was the speaker of the Somali parliament, and briefly an interim President of Somalia in 1969.
</item 35>

<item 36>
2011 Family Circle Cup – Doubles
Mirza and Vesnina reached the final, where they won against the American pair of Bethanie Mattek-Sands and Meghann Shaughnessy 6–4, 6–4.
</item 36>

<item 37>
Elza Ibrahimova
She also composed romances, Sonatas and Quartets. The composer's works "Ey vətən" (sung by Rashid Behbudov) described Azerbaijan all over the world. She wrote
music to the hundreds of poems of Azerbaijan poets and tens of poetic examples in Russian.
</item 37>

<item 38>
Mushkil
Mushkil (Urdu: , "lit." difficult) is an Urdu film which was released on 1995 across theaters in Pakistan. The film dealt with the issue of child-camel-jockeys
illegally trafficked from the third world into the numerous Arab countries. The super-hit film music was composed by Amjad Bobby. Hit tracks included "Dil Ho
Gaya Hai Tera Deewana" and "Mushkil Hai Bara Mushkil Hai".
</item 38>

<item 39>
Mahmoud Mirza
Mahmoud Mirza (9 October 1905 – 2 July 1988) Iranian prince of Qajar Dynasty, was the son of Mohammad Ali Shah Qajar.
</item 39>

<item 40>
Hamma Hammami
Hamma Hammami was born on 8 January 1952 in El Aroussa, Tunisia. He is married to the human rights lawyer Radhia Nasraoui. Together they have three daughters,
Nadia, Oussaïma and Sarah.
</item 40>

<item 41>
Abdullah Khadr
Abdullah Khadr was born in 1981 in Ottawa, Ontario, Canada as the second child and first son to Ahmed Khadr and his wife Maha el-Samnah, while his father was
still in graduate school in computer science. As a child, Abdullah claimed his vision of Jannah (paradise) involved fast cars. He was the oldest of five boys,
and had two sisters, one older and one much younger.
</item 41>

<item 42>
Gideon Mer
Gideon Mer (, born 1894 in Panevėžys, died 22 March 1961 in Rosh Pinna) was an Israeli scientist whose work was mostly concerned with the eradication of
malaria. He was the father of Arna Mer-Khamis and the grandfather of Juliano Mer-Khamis.
</item 42>

<item 43>
Xiao Zixian
Xiao Zixian's grandfather was Xiao Daocheng (Emperor Gao of Southern Qi), and his father was Emperor Gao's second son Xiao Ni the Prince of Yuzhang.
</item 43>

<item 44>
Mohammad Ebrahimi
Mohammad Ebrahimi (born 1 November 1984) is an Iranian footballer who plays as a forward for Pars Jonoubi in the Persian Gulf Pro League
</item 44>

<item 45>
Shakespeare Wallah
Shakespeare Wallah is a 1965 Merchant Ivory Productions film. The story and screenplay are by Ruth Prawer Jhabvala, about a travelling family theatre troupe of
English actors in India, who perform Shakespeare plays in towns across India, amidst a dwindling demand for their work and the rise of Bollywood. Madhur Jaffrey
won the Silver Bear for Best Actress at the 15th Berlin International Film Festival for her performance. The music was composed by Satyajit Ray.
</item 45>

<item 46>
Bahadur Shah Zafar
Mirza Abu Zafar Sirajuddin Muhammad Bahadur Shah Zafar (24 October 1775 -- 7 November 1862) was the last Mughal emperor. He was the second son of Akbar ll of
and became the successor to his father, Akbar II, upon his death on 28 September 1837. He was a nominal Emperor, as the Mughal Empire existed in name only and
his authority was limited only to the city of Delhi (Shahjahanabad). Following his involvement in the Indian Rebellion of 1857, the British exiled him to
Rangoon in British - controlled Burma, after convicting him on conspiracy charges.
</item 46>

<item 47>
Ibrahim Shihata
At the age of 20, Ibrahim Shihata graduated with a BA in law from Cairo University Law School at the top of his class. He originally planned to continue his
education in the United States, but then received an offer from the Conseil d’Etat to work as a legal advisor in the Ministry of Health.
</item 47>

<item 48>
Roza Eskenazi
Eskenazi was born Sarah Skinazi to an impoverished Sephardic Jewish family in Istanbul, in the Constantinople Vilayet of the Ottoman Empire. Throughout her
career she hid her real date of birth, and claimed to have been born in 1910. In fact, she was at least a decade older, and was likely born sometime between
1895 and 1897. Her father, Avram Skinazi, was a rag dealer. In addition to Roza, he and his wife Flora had two sons, Nisim, the eldest, and Sami.
</item 48>

<item 49>
Wang Shen'ai
Wang Shen'ai was the daughter of the official Wang Xianzhi, the son of the famed official and calligrapher Wang Xizhi. Her mother Princess Xin'an was the
daughter of Emperor Jianwen, making her and her husband cousins. In 396, while he was still crown prince under his father Emperor Xiaowu, they married, and she
became crown empress. She was 12, and he was 14. As he was described to be so developmentally disabled that he could not speak or dress himself, or express
whether he was full or hungry, it was unlikely that their marriage was consummated; in any case, they had no children. Later that year, after Emperor Xiaowu was
killed by his concubine Honoured Lady Zhang after humiliating her, Emperor An became emperor. In 397, she was created empress.
</item 49>

<item 50>
Abbas Ibn al-Ahnaf
Abu al-Fadl Abbas Ibn al-Ahnaf, (750 in Basra-809), Arabic, عباس بن الأحنف, was an Arab Abbasid poet from the clan of Hanifa. His work consists solely of love
poems (ghazal). It is "primarily concerned with the hopelessness of love, and the personae in his compositions seems resigned to a relationship of deprivation".
The vocabulary he chose was simple and his style is fluent and easy.
</item 50>

<item 51>
Shield of Solomon
Shield of Solomon is a documentary by Igal Hecht and Chutzpa Productions about the story of four War in Darfur refugees who have found sanctuary in the Jewish
state of Israel.
</item 51>

<item 52>
Jean-Michel Oughourlian
Jean-Michel Oughourlian was born on 20 August 1940 in Beirut, Lebanon, to an Armenian father who fled the 1915-1922 genocide and a Colombian mother. He arrived
in France at the age of ten.
</item 52>

<item 53>
Abdullah bin Mutaib Al Saud
Abdullah bin Mutaib bin Abdullah Al Saud (born 13 October 1984) is a Saudi show jumping rider and a member of House of Saud.
</item 53>

<item 54>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 54>

<item 55>
Shiromaniam Madhavan
Shiromaniam Madhavan (1944 - 29 June 1994), son of a founding member of the National Federation Party (NFP), was a Fiji Indian politician who served in the
Labasa Town Council and the House of Representatives. He contested numerous elections for different political parties.
</item 55>

<item 56>
Mizraab
Mizraab (Urdu: مضراب, literal English translation: "a plectrum made by hand from a continuous strand of iron used to strike the strings of the sitar") is a
progressive rock and metal band from Karachi, Sindh, Pakistan, formed in 1997. Founded by vocalist, lead guitarist and songwriter, Faraz Anwar, the band's
initial line-up was with Faraz Anwar on vocals, Khalid Khan on bass and Akhtar Qayyum on percussions, since then there had been many changes in the line-up the
only consistent member being Faraz himself. The band have been influential on many contemporary musical artists, and have gained a large cult following despite
garnering little radio or music video airplay.
</item 56>

<item 57>
Khasim Mirza
Born to an Indian father and a Filipina mother, Mirza played for the University of Santo Tomas Growling Tigers in the University Athletic Association of the
Philippines for three seasons (2007 to 2009). He then played for the Philippine Patriots in the Asean Basketball League from 2009 to 2010 before being drafted
16th overall in the second round of the 2010 PBA draft by PBA expansion team Meralco Bolts.
</item 57>

<item 58>
Umayyad Caliphate
Conflicts over Uthman's policies led to his murder in 656. Ali, the cousin and son - in - law of Muhammad, became caliph and moved his capital from Medina to
Kufa. He soon met with resistance from several factions, especially from Muawiyah, the governor of Syria, who wanted Uthman's murderers arrested. Muhammad's
wife, Aisha, and two companions of Muhammad, Talhah and Al - Zubayr, supported this demand. The conflict resulted in the First Fitna (``civil war '') from 656
until 661. Ali was victorious against Aisha in the Battle of the Camel in 656 but the Battle of Siffin (July 657) against Muawiyah was inconclusive. Ali's
position als Caliph was weakened when he first agreed to an arbitration but then refused to accept the verdict, that both Ali and Muawiyah should step down and
a new Caliph be chosen. In 661, the most vociferous opponents of the arbitration, the Kharijites, tried to kill both rivals; while Ali was killed, the attempt
on Muawiyah failed.
</item 58>

<item 59>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 59>

<item 60>
An-Nasir Dawud
An-Nasir Dawud was the son of Al-Mu'azzam, the Ayyubid Sultan of Damascus from 1218 to 1227. On his father's death, An-Nasir succeeded, but soon faced
opposition from his uncle, Al-Kamil of Egypt, who made war on him, conquering Jerusalem and Nablus. An-Nasir appealed for help to his other uncle, Al-Ashraf,
ruler of Harran. Al-Ashraf, however, betrayed his nephew, coming to an agreement with Al-Kamil to divide An-Nasir's lands between them - Al-Ashraf would take
Damascus and the north, while Al-Kamil took control of Palestine.
</item 60>

<item 61>
Hatef Esfahani
Hatef Esfahani was born in Isfahan (Esfahan), a central province of Iran, and most likely he died there in 1783. (Some documents also indicate that he died in
1777). Hatef's date of birth is unknown. He was contemporary to at least seven rulers of Iran, namely Shah Rukh of Persia (ruled 1748–1796), Karim Khan Zand (r.
1760–1779), Abolfath Khan, Mohammad Ali Khan, Sadiq Khan Zand, and Ali Murad Khan (all from Zand dynasty who ruled 1779–1785), and Agha Mohammad Khan, the
founder of Qajar dynasty (r. 1781–1797). He studied mathematics, medicine, philosophy, literature, and foreign languages (Turkish and Arabic). He had a son and
a daughter. His daughter, named Beygom, married poet Mirza Ali Akbar Naziri.
</item 61>

<item 62>
Mahmoud Ahmadinejad
Mahmoud Ahmadinejad ( ), born Mahmoud Sabbaghian (, 28 October 1956), is an Iranian politician who served as the sixth President of Iran from 2005 to 2013. He
was also the main political leader of the Alliance of Builders of Islamic Iran, a coalition of conservative political groups in the country.
</item 62>

<item 63>
Ali
While Sunnis consider Ali the fourth and final of the Rashidun (rightly guided) caliphs, Shia Muslims regard Ali as the first Imam after Muhammad due to their
interpretation of the events at Ghadir Khumm. Shia Muslims also believe that Ali and the other Shia Imams (all of whom are from the Ahl al-Bayt, Muhammad's
household) are the rightful successors to Muhammad. Ali has also received recognition from a variety of non-Muslim organizations, such as the United Nations and
the World Organization for Human Rights, for his governance and social justice.
</item 63>

<item 64>
Ali Asghar Modir Roosta
Modir Roosta is a former member of Iran national football team. He was also a Futsal player and appeared for Iran national futsal team at the FIFA Futsal World
Cup 1992.
</item 64>

<item 65>
Amma Ariyan
Amma Ariyan (Malayalam: അമ്മ അറിയാന്, translation: "What i want my mother to know") is a 1986 Malayalam film directed by avant-garde filmmaker John Abraham. The
story revolves around the incidents following the death of a young Naxalite, upon whose death his friends travel to the village where his mother lives to inform
her of the death of her only son.
</item 65>

<item 66>
Avicenna
Avicenna was born c. 980 in Afšana, a village near Bukhara (in present-day Uzbekistan), the capital of the Samanids, a Persian dynasty in Central Asia and
Greater Khorasan. His mother, named Setareh, was from Bukhara; his father, Abdullah, was a respected Ismaili scholar from Balkh, an important town of the
Samanid Empire, in what is today Balkh Province, Afghanistan, although this is not universally agreed upon. His father worked in the government of Samanid in
the village Kharmasain, a Sunni regional power. After five years, his younger brother, Mahmoud, was born. Avicenna first began to learn the Quran and literature
in such a way that when he was ten years old he had essentially learned all of them.
</item 66>

<item 67>
Ahmed Salah Hosny
Ahmed Salah Mohammed Hosny Hassan (born 11 July 1979) is a footballer from Egypt who played for VfB Stuttgart and the Egypt national football team. Recently,
Hosny turned to art since he has worked with Amr Diab and Mohamed Hamaki in composing songs in their music albums, and most recently he has played a role (Fu'ad
Hareedy) in the Egyptian series "Sharbat Looz" which has been premiered in the holy month of Ramadan (July 2012).
</item 67>

<item 68>
Jibrell Ali Salad
President Jibrell Ali Salaad was born 1939 in Laasqoray in Sanaag region of Somalia. His full name is Jibrell Ali Salaad Aadan Garaad Awl. He is a member of the
Warsangeli Royal family, one of the oldest royal dynasties in Somalia which dates back to the 13th century.
</item 68>

<item 69>
Sultan bin Saud
Sultan bin Saud bin Abdulaziz Al-Saud is the son of King Saud and the grandson of King Abdulaziz the first monarch of Saudi Arabia. His mother was Munirah Al
Haboot Al Mutairi. He is the brother of Prince Abdulrahman bin Saud, the godfather of Al-Nasr, and the uncle of Prince Faisal bin Abdulrahman Al Saud and Mamdoh
bin Abdulrahman bin Saud, two of Al-Nasr presidents.
</item 69>

<item 70>
Abdullah Mahmoud al-Khalidi
Abdullah Mahmoud al-Khalidi () was a Syrian Armed Forces major general who has been described as "one of Syria's foremost experts in aviation". He was allegedly
assassinated by the opposition on 30 October 2012 in the Rukn-Eddin neighborhood of Damascus, after leaving his car. Opposition activists denied this report and
claimed that the Syrian government was behind the assassination because al-Khalidi planned to defect.
</item 70>

<item 71>
Pierre Goldman
Pierre Goldman was born near the end of World War II, the illegitimate son of Alter Mojze Goldman and Janine Sochaczewska, who were active in the FTP-MOI
Resistance movement. After the liberation of France, his parents separated, and his father, in concert with a group of former FTP-MOI members, kidnapped him. At
that time, Alter said that he took Pierre so that he would not grow up in the country that had seen the elimination of so many Jews. Thereafter, he had only
sporadic contact with his mother, who returned to Poland.
</item 71>

<item 72>
Chaya Mushka Schneersohn
Chaya Mushka Schneersohn was the daughter of Rabbi Dovber Schneuri, the second Rebbe of the Chabad Hasidic movement, and the wife of Rabbi Menachem Mendel
Schneersohn the third Rebbe.
</item 72>

<item 73>
Azam Taleghani
Born in Iran, Taleghani is the daughter of Ayatollah Mahmoud Taleghani. She served time in prison during the Pahlavi regime. After the Iranian Revolution she
was a member of the Iranian parliament, founded "Jame'e Zanan Mosalman" (Society of Muslim women), and published "Payam e Hajar" Weekly, an Islamic journal
about women and women's rights. In 2003 she protested against the death of Zahra Kazemi. Both in 2001 and 2009, Taleghani submitted her candidacy for Iran's
presidential elections, but, like all women's candidacies, her candidacy was rejected by Iran's Guardian Council .
</item 73>

<item 74>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 74>

<item 75>
Islamic Iran Solidarity Party
Islamic Iran Solidarity Party (; "Hezb-e Hambastegi-e Iran-e Eslami") is an Iranian reformist political party founded in 1998, by 10 members of Parliament of
Iran. The party is a member of Council for coordinating the Reforms Front and publishes newspaper "Hambastegi". Ali Asghar Ahmadi is currently the General
Secretary, an office previously held by Ebrahim Asgharzadeh and Mohamadreza Raahchamani. They have supported Mohammad Khatami in 2001 election, Mehdi Karoubi in
2005 and Mir-Hossein Mousavi in 2009.
</item 75>

<item 76>
Tahmasp I
Tahmasp I (; , ) (22 February 1514 – 14 May 1576) was an influential Shah of Iran, who enjoyed the longest reign of any member of the Safavid dynasty. He was
the son and successor of Ismail I.
</item 76>

<item 77>
Umayyad Caliphate
The Hashimiyya movement (a sub-sect of the Kaysanites Shia), led by the Abbasid family, overthrew the Umayyad caliphate. The Abbasids were members of the Hashim
clan, rivals of the Umayyads, but the word "Hashimiyya" seems to refer specifically to Abu Hashim, a grandson of Ali and son of Muhammad ibn al-Hanafiyya.
According to certain traditions, Abu Hashim died in 717 in Humeima in the house of Muhammad ibn Ali, the head of the Abbasid family, and before dying named
Muhammad ibn Ali as his successor. This tradition allowed the Abbasids to rally the supporters of the failed revolt of Mukhtar, who had represented themselves
as the supporters of Muhammad ibn al-Hanafiyya.
</item 77>

<item 78>
Jamsetji Tata
Jamsetji Tata joined his father in Mumbai at the age of 14 and enrolled at the Elphinstone College completing his education as a 'Green Scholar' (an equivalent
of a graduate). He was married to Hirabai Daboo while he was still a student. He graduated from college in 1858 and joined his father's trading firm. It was a
turbulent time to start a business as the Indian Rebellion of 1857 had just been suppressed by the British government.
</item 78>

<item 79>
Yasyn Khamid
Yasyn Khamid (; born 10 January 1993 in Kharkiv, Ukraine) is a professional Ukrainian football striker of Egyptian descent who last played for Zira FK in the
Azerbaijan Premier League.
</item 79>

<item 80>
Loekman Hakim
Loekman Hakim was born in Cianjur, West Java, Indonesia, on December 30, 1975, to Eman Sulaeman and Iis Martini. Loekman is the third child of five siblings.
His father was a teacher at SMP 5 Bandung. Loekman married Rika Nurhayati and have two child.
</item 80>

<item 81>
Mahmoud Karim
Mahmoud el Karim (1916–1999) was a squash player from Egypt. He won the British Open men's title four consecutive times from 1947–1950.
</item 81>

<item 82>
Lina Medina
Medina has never revealed the father of the child nor the circumstances of her impregnation. Escomel suggested that she might not actually know herself, as she
"couldn't give precise responses". Lina's father was arrested on suspicion of child sexual abuse, but he was released due to lack of evidence and the biological
father was never identified. Her son grew up healthy. He died in 1979 at the age of 40.In young adulthood, Medina worked as a secretary in the Lima clinic of
Lozada, which gave her an education and helped put her son through high school. She married Raúl Jurado, who fathered her second son in 1972. As of 2002, they
lived in a poor district of Lima known as "Chicago Chico". She refused an interview with Reuters that year, just as she had turned away many reporters in years
past.
</item 82>

<item 83>
Ran Zhi
Ran Zhi, as Ran Min's oldest son, was created crown prince when he proclaimed the new state in 350 after overthrowing the Later Zhao emperor Shi Jian and
declared himself emperor. He created Ran Zhi's mother Lady Dong empress. After he was captured and executed by Former Yan's prince Murong Jun in 352, Empress
Dong tried to hold out but was eventually forced to surrender. Murong Jun created her the Lady Fengxi and created Ran Zhi the Marquess of Haibin. In 354, the
Former Yan official Song Bin (宋斌) was accused of leading a plot to have Ran Zhi made emperor, and it was said that all who were involved were executed —
implying, but not explicitly stating, that Ran Zhi was executed as well. A number of officials named Ran during the later Northern Wei Dynasty claimed descent
from Ran Min, presumably through Ran Zhi.
</item 83>

<item 84>
Umayyad Caliphate
Around 746, Abu Muslim assumed leadership of the Hashimiyya in Khurasan. In 747, he successfully initiated an open revolt against Umayyad rule, which was
carried out under the sign of the black flag. He soon established control of Khurasan, expelling its Umayyad governor, Nasr ibn Sayyar, and dispatched an army
westwards. Kufa fell to the Hashimiyya in 749, the last Umayyad stronghold in Iraq, Wasit, was placed under siege, and in November of the same year Abu al-Abbas
was recognized as the new caliph in the mosque at Kufa.[citation needed] At this point Marwan mobilized his troops from Harran and advanced toward Iraq. In
January 750 the two forces met in the Battle of the Zab, and the Umayyads were defeated. Damascus fell to the Abbasids in April, and in August, Marwan was
killed in Egypt.
</item 84>

<item 85>
Khaled Al Zakiba
Khaled Al Zakiba is Qatari footballer who is a defender for Muaither . He is a member of the Qatar national football team.
</item 85>

<item 86>
Abdolali Bazargan
Abdolali Bazargan ( ; born 14 August 1943 in Tehran, Iran) is an Iranian liberal politician, writer and intellectual who is current deputy leader of Freedom
Movement of Iran. He was one of five major figures in the Green Movement to author a manifesto calling for the resignation of Iranian President Mahmoud
Ahmadinejad in 2009.
</item 86>

<item 87>
The Miracle Child
The Miracle Child (French: L'enfant du miracle) is a 1932 French science fiction film based on a play of the same name by Robert Charvay and Paul Gavault. The
plot of the film centers around a widow named Blanche Montel who endeavours to find a man with whom to produce a child so that she can pretend that the child
was her late husband's and so inherit a fortune. In a scene which has been cited as particularly humorous, a few characters interrupt a Spiritualist séance and
are subsequently believed to be ghosts. Ginette Leclerc's minor role in "The Miracle Child" was one of her first acting roles in a long and successful career.
</item 87>

<item 88>
Liliana Mumy
Her father is actor Bill Mumy. Among his many roles, her father appeared as a child in the 1961 The Twilight Zone episode ``It's a Good Life '', and Liliana
appeared with her father, as his child, in the revival series' 2003 sequel episode`` It's Still a Good Life''. She currently voices Beth Tezuka, in the animated
web series Bravest Warriors and Leni Loud in the Nickelodeon TV series The Loud House, and has been joined by her father on some episodes of both shows.
</item 88>

<item 89>
Kamshad Kooshan
Since graduating from San Francisco State University and studying at American Conservatory of Theater, Kamshad Kooshan has written and directed three short
films, with the last one, The Last Illusion touring such venues as American Film Institute and UCLA Film & Television Archive. He has taught at the Graduate
Motion Picture & Video department of Academy of Art University in San Francisco for four years.
</item 89>

<item 90>
Dmitry Borisovich
Dmitry Borisovich (; 11 September 1253, Rostov – 1294, Rostov) was a Russian nobleman. He was the eldest of the three sons of Prince Rostov Boris Vasylkovych
from his marriage to Princess Maria Yaroslavna of Murom. He was Prince of Rostov (1278–1286 and 1288–1294) and Prince of Uglich (1285–1288).
</item 90>

<item 91>
Mahmoud Salem
Mahmoud Salem (; 1931 - 24 February 2013) was an eminent Egyptian author who was known for children books and mystery series.
</item 91>

<item 92>
Invisible Child
Invisible Child is a 1999 American television drama film starring Rita Wilson as a mother who imagines she has three children when she has only two. Fearing his
wife may be institutionalized because of her delusional disorder, her husband goes along with this charade as though it is perfectly normal. The 10-year-old
daughter assists her father in facilitating the delusion. The youngest child seems to really believe that he has a sister named "Maggie." They hire a nanny who
initially goes along with the family's unusual situation, but she becomes concerned about the effects on the real children and reports the family to child
protective services.
</item 92>

<item 93>
Bahram Mirza
Bahram Mirza Moezz-od-Dowleh Qajar (1806–1882) () was the second son of Abbas Mirza who was the youngest son of Fat'h Ali Shah Qajar. He was an educated and
erudite man expert on many subjects, which won him the nickname of "Mollah Bahram" (Knowledgeable Bahram). As the uncle of Naser al-Din Shah, he was the
minister of justice during his reign.
</item 93>

<item 94>
Mu'awiya ibn Hisham
Mu'awiya ibn Hisham () was an Arab general, the son of the Umayyad Caliph Hisham ibn Abd al-Malik (r. 723–743), who distinguished himself in the Arab–Byzantine
Wars. His son, Abd al-Rahman ibn Mu'awiya, was the founder of the Emirate of Córdoba and the Umayyad line of al-Andalus.
</item 94>

<item 95>
Dmitri N. Smirnov (footballer)
Dmitri Nikolayevich Smirnov (; born 9 November 1980 in Moscow) is a Russian footballer. He is not related to Dmitry Alexandrovich Smirnov with whom he played on
the same team for several years for FC Torpedo-ZIL Moscow, Luch and Tom. To avoid confusion, he is usually referred to as Dmitri N. Smirnov.
</item 95>

<item 96>
Naji Shushan
Naji Shushan (; born January 14, 1981 in Tripoli, Libya) is a Libyan football defender currently playing for Alahly. He was a member of the Libya national
football team.
</item 96>

<item 97>
Omar bin Laden
Omar bin Osama bin Mohammed bin Awad bin Laden (, "ʿUmar bin ʾUsāmah bin Muḥammad bin ʿAwaḍ bin Lādin"; born March 1, 1982), better known as Omar bin Laden, is
one of the sons of Osama bin Laden and his first wife and first cousin Najwa Ghanem (see Bin Laden family). He is the fourth-eldest son among 20 children of
Osama bin Laden. Older reports have described Omar and his brother Abdallah bin Laden as nephews or cousins of Osama bin Laden.
</item 97>

<item 98>
Roberto Irineu Marinho
Roberto Irineu Marinho was born in Rio de Janeiro, RJ, the eldest son of three of the late Roberto Marinho.
</item 98>

<item 99>
Ibrahim Shoukry
Ibrahim Shoukry was born on September 22, 1916 in Cairo to a wealthy well-reputed Egyptian family, son of Mahmoud Pasha Shoukry.
</item 99>

<item 100>
Massimo Taccon
Massimo Taccon (born May 19, 1967) is an Italian painter, sculptor and writer who, during his 'Ismahel period' (1997–2002), signed his artworks with the
pseudonym ISMAHEL. He is the founder, thinker and theoretician of an art movement called Critical Meditavism ("Meditavismo Critico"), whose manifesto was posted
to blogspot.com in September 2010.
</item 100>
=== END ITEM id=1ce700bb01eab36c ===

=== ITEM id=127837fd8e5eddad ===
Gold sentences and facts:
Sentence 0: Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
  Fact 0.0: Sebastian Cabot was born in 1474 and died in December 1557.
  Fact 0.1: Sebastian Cabot was an Italian explorer.
  Fact 0.2: Sebastian Cabot was likely born in the Venetian Republic.
  Fact 0.3: Sebastian Cabot was the son of Italian explorer John Cabot (Giovanni Caboto).
  Fact 0.4: Sebastian Cabot's mother was Mattea, the Venetian wife of John Cabot.
Sentence 1: John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site. However, alternative locations have also been proposed.
  Fact 1.0: John Cabot (Giovanni Caboto) was born circa 1450 and died circa 1500.
  Fact 1.1: John Cabot was a Venetian navigator and explorer.
  Fact 1.2: John Cabot's 1497 discovery of the coast of North America was made under the commission of Henry VII of England.
  Fact 1.3: John Cabot's 1497 discovery was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century.
  Fact 1.4: The Canadian and British governments both elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site, to mark the 500th anniversary of Cabot's expedition.
  Fact 1.5: Alternative locations for Cabot's first landing site have also been proposed.
Sentence 2: José Ulises Solís Perez (born August 28, 1981 in Guadalajara, Jalisco, Mexico) is a Mexican professional boxer and is the current IBF light Flyweight champion. He recently got into a street fight with light middleweight champ Saul Alvarez and had his jaw broken. He plans on pressing charges against Alvarez. His brother also is current WBA Super Featherweight Champion Jorge Solís.
  Fact 2.0: José Ulises Solís Perez was born on August 28, 1981, in Guadalajara, Jalisco, Mexico.
  Fact 2.1: José Ulises Solís Perez is a Mexican professional boxer.
  Fact 2.2: José Ulises Solís Perez is the current IBF light flyweight champion.
  Fact 2.3: José Ulises Solís Perez recently got into a street fight with light middleweight champ Saul Alvarez and had his jaw broken.
  Fact 2.4: José Ulises Solís Perez plans on pressing charges against Alvarez.
  Fact 2.5: José Ulises Solís Perez's brother Jorge Solís is the current WBA Super Featherweight Champion.
Sentence 3: Paula Santiago (born 1969 in Guadalajara) is a Mexican mixed media artist whose works have been displayed at the Monterrey Museum of Modern Art and several galleries in Europe and North America. Most of her work stands out by being made with her own blood and hair.
  Fact 3.0: Paula Santiago was born in 1969 in Guadalajara.
  Fact 3.1: Paula Santiago is a Mexican mixed media artist.
  Fact 3.2: Paula Santiago's works have been displayed at the Monterrey Museum of Modern Art.
  Fact 3.3: Paula Santiago's works have been displayed at several galleries in Europe and North America.
  Fact 3.4: Most of Paula Santiago's work is made with her own blood and hair.

Retrieved items:
<item 1>
Edward Winslow
Edward Winslow (18 October 1595 -- 8 May 1655) was a Separatist who traveled on the Mayflower in 1620. He was one of several senior leaders on the ship and also
later at Plymouth Colony. Both Edward Winslow and his brother, Gilbert Winslow signed the Mayflower Compact. In Plymouth he served in a number of governmental
positions such as assistant governor, three times was governor and also was the colony's agent in London. In early 1621 he had been one of several key leaders
on whom Governor Bradford depended after the death of John Carver. He was the author of several important pamphlets, including Good Newes from New England and
co-wrote with William Bradford the historic Mourt's Relation, which ends with an account of the First Thanksgiving and the abundance of the New World. In 1655
he died of fever while on a British naval expedition in the Caribbean against the Spanish. He is the only Plymouth colonist with an extant portrait, and this
can be seen at Pilgrim Hall, Plymouth, Massachusetts.
</item 1>

<item 2>
John Cabot
John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the
commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To
mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as
representing Cabot's first landing site. However, alternative locations have also been proposed.
</item 2>

<item 3>
Greeks
Notable Greek seafarers include people such as Pytheas of Marseilles, Scylax of Caryanda who sailed to Iberia and beyond, Nearchus, the 6th century merchant and
later monk Cosmas Indicopleustes (Cosmas who sailed to India) and the explorer of the Northwestern passage Juan de Fuca. In later times, the Romioi plied the
sea-lanes of the Mediterranean and controlled trade until an embargo imposed by the Roman Emperor on trade with the Caliphate opened the door for the later
Italian pre-eminence in trade.
</item 3>

<item 4>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 4>

<item 5>
Francisco de Eliza
Francisco de Eliza y Reventa (1759 – February 19, 1825) was a Spanish naval officer, navigator, and explorer. He is remembered mainly for his work in the
Pacific Northwest. He was the commandant of the Spanish post in Nootka Sound on Vancouver Island, and led or dispatched several exploration voyages in the
region, including the Strait of Juan de Fuca and the Strait of Georgia.
</item 5>

<item 6>
Sebastian Cabot (explorer)
Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of
Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
</item 6>

<item 7>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 7>

<item 8>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 8>

<item 9>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 9>

<item 10>
Francisco de Orellana
Francisco de Orellana (; 1511 – November 1546) was a Spanish explorer and conquistador. He completed the first known navigation of the entire length of the
Amazon River, which initially was named "Rio de Orellana." He also founded the city of Guayaquil in what is now Ecuador.
</item 10>
=== END ITEM id=127837fd8e5eddad ===

=== ITEM id=65eccf18ed2f142f ===
Gold sentences and facts:
Sentence 0: The Tucson Amigos were a soccer club based in Tucson, Arizona that competed in the SISL, USISL and United Soccer Leagues. Founder of the Tucson Amigos was Dennis Archer a local business owner of the Tucson Amigos Indoor Soccer Center.
  Fact 0.0: The Tucson Amigos were a soccer club based in Tucson, Arizona.
  Fact 0.1: The Tucson Amigos competed in the SISL.
  Fact 0.2: The Tucson Amigos competed in the USISL.
  Fact 0.3: The Tucson Amigos competed in the United Soccer Leagues.
  Fact 0.4: Dennis Archer was the founder of the Tucson Amigos.
  Fact 0.5: Dennis Archer was a local business owner of the Tucson Amigos Indoor Soccer Center.
Sentence 1: In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991 National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
  Fact 1.0: In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League season.
  Fact 1.1: Miranda earned Rookie of the Year honors with the Amigos.
  Fact 1.2: Miranda graduated from Sunnyside High School.
  Fact 1.3: In 1990, Miranda entered Yavapai College.
  Fact 1.4: Miranda was a member of the 1990 National Junior College Champions men's soccer team at Yavapai College.
  Fact 1.5: Miranda was a member of the 1991 National Junior College Runner-Up men's soccer team at Yavapai College.
  Fact 1.6: Miranda transferred to Sangamon State for the 1992 and 1993 seasons.
  Fact 1.7: In 1993, Sangamon State won the NAIA national men's soccer championship.
  Fact 1.8: In 1996, Miranda played for the New Mexico Chiles in the USISL Select League.
  Fact 1.9: In 1997, Miranda moved to the Arizona Sahuaros of the USISL D-3 Pro League.
  Fact 1.10: Miranda broke his leg during the 1997 season.
  Fact 1.11: Miranda's broken leg led to his taking the boys' head coaching position at Sunnyside High School.
  Fact 1.12: Miranda returned to playing in 2000 with the Tucson Fireballs.
  Fact 1.13: In 2009, Miranda became an assistant coach of the women's team at Pima Community College.

Retrieved items:
<item 1>
Khasim Mirza
Born to an Indian father and a Filipina mother, Mirza played for the University of Santo Tomas Growling Tigers in the University Athletic Association of the
Philippines for three seasons (2007 to 2009). He then played for the Philippine Patriots in the Asean Basketball League from 2009 to 2010 before being drafted
16th overall in the second round of the 2010 PBA draft by PBA expansion team Meralco Bolts.
</item 1>

<item 2>
Al Michaels (American football)
After attending Ohio State University, he joined the Akron Pros of the National Football League, and played a total of 14 games for the team in the 1923 and
1924 seasons, earning first-team All-Pro honors in 1923. In 1925, he played for the Cleveland Bulldogs, appearing in all 14 of the team's contests. The
following year, Michaels joined the Cleveland Panthers of the new American Football League and appeared in all five games the team played before folding.
</item 2>

<item 3>
Montreal Expos
Immediately after the minor league Triple - A Montreal Royals folded in 1960, political leaders in Montreal sought an MLB franchise, and when the National
League evaluated expansion candidates for the 1969 season, it awarded a team to Montreal. Named after the Expo 67 World's Fair, the Expos originally played at
Jarry Park Stadium before moving to Olympic Stadium in 1977. The Expos failed to post a winning record in any of their first ten seasons. The team won its only
division title in the strike - shortened 1981 season, but lost the 1981 National League Championship Series (NLCS) to the Los Angeles Dodgers. The team was sold
in 1991 by its majority, founding owner, Charles Bronfman, to a consortium headed by Claude Brochu. Felipe Alou was promoted to the team's field manager in
1992, becoming MLB's first Dominican - born manager. He led the team to four winning seasons, including 1994, where the Expos had the best record in baseball
before a players' strike ended the season. Alou became the Expos leader in games managed (1409).
</item 3>

<item 4>
Gerry Morielli
In 1978, Morielli signed with the Houston Hurricane of the North American Soccer League. He would play three seasons with the Hurricane. In the fall of 1978, he
began his indoor career with the Houston Summit of the Major Indoor Soccer League. The Summit drew most of its roster from the Hurricane. After two seasons with
the Summit, Morielli moved to the Baltimore Blast for one season before finishing his career with the Hartford Hellions.
</item 4>

<item 5>
Montreal Impact
The Montreal Impact () is a Canadian professional soccer team based in Montreal, Quebec. The Impact competes as a member of the Eastern Conference in Major
League Soccer (MLS). The team began play in 2012 as an expansion team of the league, being the league's third Canadian club, and replaced the North American
Soccer League team of the same name.
</item 5>

<item 6>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 6>

<item 7>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 7>

<item 8>
Major League Baseball
Major League Baseball (MLB) is a professional baseball organization, the oldest of the four major professional sports leagues in the United States and Canada. A
total of 30 teams play in the National League (NL) and American League (AL), with 15 teams in each league. The NL and AL operated as separate legal entities
from 1876 and 1901 respectively. After cooperating but remaining legally separate entities since 1903, the leagues merged into a single organization led by the
Commissioner of Baseball in 2000. The organization also oversees Minor League Baseball, which comprises about 240 teams affiliated with the Major League clubs.
With the World Baseball Softball Confederation, MLB manages the international World Baseball Classic tournament.
</item 8>

<item 9>
Danny Murphy (second baseman)
Daniel Francis Murphy (August 11, 1876 in Philadelphia, Pennsylvania – November 22, 1955 in Jersey City, New Jersey) was a second baseman in Major League
Baseball from 1900 to 1915. He managed the Jersey City Skeeters in 1919.
</item 9>

<item 10>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 10>
=== END ITEM id=65eccf18ed2f142f ===

=== ITEM id=c33f056612f0166a ===
Gold sentences and facts:
Sentence 0: Myanmar (myan-MAR i/miɑːnˈmɑːr/ mee-ahn-MAR, /miˈɛnmɑːr/ mee-EN-mar or /maɪˈænmɑːr/ my-AN-mar (also with the stress on first syllable); Burmese pronunciation: [mjəmà]),[nb 1] officially the Republic of the Union of Myanmar and also known as Burma, is a sovereign state in Southeast Asia bordered by Bangladesh, India, China, Laos and Thailand. One-third of Myanmar's total perimeter of 1,930 km (1,200 miles) forms an uninterrupted coastline along the Bay of Bengal and the Andaman Sea. The country's 2014 census revealed a much lower population than expected, with 51 million people recorded. Myanmar is 676,578 square kilometres (261,227 sq mi) in size. Its capital city is Naypyidaw and its largest city is Yangon (Rangoon).
  Fact 0.0: Myanmar is pronounced myan-MAR, mee-EN-mar, or my-AN-mar in English, with the stress possibly on the first syllable, and [mjəmà] in Burmese.
  Fact 0.1: Myanmar's official name is the Republic of the Union of Myanmar.
  Fact 0.2: Myanmar is also known as Burma.
  Fact 0.3: Myanmar is a sovereign state in Southeast Asia.
  Fact 0.4: Myanmar is bordered by Bangladesh, India, China, Laos and Thailand.
  Fact 0.5: One-third of Myanmar's total perimeter of 1,930 km (1,200 miles) forms an uninterrupted coastline along the Bay of Bengal and the Andaman Sea.
  Fact 0.6: The country's 2014 census revealed a much lower population than expected, with 51 million people recorded.
  Fact 0.7: Myanmar is 676,578 square kilometres (261,227 sq mi) in size.
  Fact 0.8: Myanmar's capital city is Naypyidaw.
  Fact 0.9: Myanmar's largest city is Yangon (Rangoon).
Sentence 1: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 1.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 1.1: Thailand, the hosts of the final tournament, decided to participate in qualification.
  Fact 1.2: Thailand had automatically qualified for the final tournament.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 2.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.2: Myanmar lies along the Indian and Eurasian Plates, to the southeast of the Himalayas.
  Fact 2.3: The Bay of Bengal is to Myanmar's west.
  Fact 2.4: The Andaman Sea is to Myanmar's south.
  Fact 2.5: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to protect them from an invasion by the Siamese army in 1827.
  Fact 3.0: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos.
  Fact 3.1: Many Laotians believe That Dam is inhabited by a seven-headed nāga.
  Fact 3.2: The seven-headed nāga is believed to have tried to protect Laotians from an invasion by the Siamese army in 1827.

Retrieved items:
<item 1>
FIFA World Cup
The current format of the competition involves a qualification phase, which currently takes place over the preceding three years, to determine which teams
qualify for the tournament phase, which is often called the World Cup Finals. After this, 32 teams, including the automatically qualifying host nation (s),
compete in the tournament phase for the title at venues within the host nation (s) over a period of about a month.
</item 1>

<item 2>
Tallebudgera Creek Dam
The Tallebudgera Creek Dam, or colloquially Tally Dam, is a decommissioned embankment dam across the upper reaches of the Tallebudgera Creek, located in the
South East region of Queensland, Australia. The initial purpose of the dam from its establishment until its decommissioning during the 1970s was for the supply
of potable water to the Gold Coast region. There is no public access to the dam.
</item 2>

<item 3>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 3>

<item 4>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 4>

<item 5>
Navacerrada Dam
Navacerrada Dam is a reservoir at Navacerrada in the Community of Madrid, Spain. At an elevation of 1200 m, its maximum surface area is .
</item 5>

<item 6>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 6>

<item 7>
2026 FIFA World Cup
''Therefore, the 2026 World Cup could be hosted by one of the remaining four confederations: CONCACAF (North America; last hosted in 1994), CAF (Africa; last
hosted in 2010), CONMEBOL (South America; last hosted in 2014), or OFC (Oceania, never hosted before), or potentially by UEFA in case no bid from those four met
the requirements.
</item 7>

<item 8>
Bridge of the Gods (land bridge)
The Bridge of the Gods was a natural dam created by the Bonneville Slide, a major landslide that dammed the Columbia River near present-day Cascade Locks,
Oregon in the Pacific Northwest of the United States. The river eventually breached the bridge and washed much of it away, but the event is remembered in local
legends of the Native Americans as the "Bridge of the Gods".
</item 8>

<item 9>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 9>

<item 10>
Switzerland
Swiss are fans of football and the national team is nicknamed the 'Nati'. The headquarters of the sport's governing body, the International Federation of
Association Football (FIFA), is located in Zürich. Switzerland hosted the 1954 FIFA World Cup, and was the joint host, with Austria, of the Euro 2008
tournament. The Swiss Super League is the nation's professional club league. For the Brasil 2014 World Cup finals tournament, the country's German-speaking
cantons will be closely monitored by local police forces to prevent celebrations beyond one hour after matches end. Europe's highest football pitch, at 2,000
metres (6,600 ft) above sea level, is located in Switzerland and is named the Ottmar Hitzfeld Stadium.
</item 10>
=== END ITEM id=c33f056612f0166a ===
