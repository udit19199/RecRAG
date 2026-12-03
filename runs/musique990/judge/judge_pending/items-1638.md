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

=== ITEM id=0e3377b15c55e8a4 ===
Gold sentences and facts:
Sentence 0: Sahibzada Jujhar Singh (14 March 1691 – 22 December 1705), the second son of Guru Gobind Singh, was born to Mata Jito at Anandpur Sahib. This event is now celebrated on April 9 each year according to the Nanakshahi Calendar).
  Fact 0.0: Sahibzada Jujhar Singh was born on 14 March 1691.
  Fact 0.1: Sahibzada Jujhar Singh died on 22 December 1705.
  Fact 0.2: Sahibzada Jujhar Singh was the second son of Guru Gobind Singh.
  Fact 0.3: Sahibzada Jujhar Singh was born to Mata Jito at Anandpur Sahib.
  Fact 0.4: The birth of Sahibzada Jujhar Singh is celebrated on April 9 each year according to the Nanakshahi Calendar.
Sentence 1: About three kilometers east of Takht Sri Harmandir Sahib is where Guru Tegh Bahadur first alighted in a garden (bagh) belonging to Nawabs Rahim Bakhsh and Karim Bakhsh, nobles of Patna, and where the sangat of Patna along with the young Guru Gobind Singh came out to receive him back from his four-year-long odyssey. A shrine commemorative of the first meeting of Tegh Bahadur and Gobind Singh was established here. Its present building was constructed during the 1970s and 1980s. An old well which is still in use and a dried stump of the Imli tree under which the sangat met Guru Tegh Bahadur still exists.
  Fact 1.0: A shrine lies about three kilometers east of Takht Sri Harmandir Sahib.
  Fact 1.1: Guru Tegh Bahadur first alighted in a garden (bagh) at that location.
  Fact 1.2: The garden belonged to Nawabs Rahim Bakhsh and Karim Bakhsh, nobles of Patna.
  Fact 1.3: The sangat of Patna, along with the young Guru Gobind Singh, came out to receive Guru Tegh Bahadur back from his four-year-long odyssey at that garden.
  Fact 1.4: A shrine commemorating the first meeting of Tegh Bahadur and Gobind Singh was established at that location.
  Fact 1.5: The present building of the shrine was constructed during the 1970s and 1980s.
  Fact 1.6: An old well, still in use, is at the shrine.
  Fact 1.7: A dried stump of the Imli tree, under which the sangat met Guru Tegh Bahadur, still exists.

Retrieved items:
<item 1>
Gaius Julius Priscus
Priscus was born in the Roman province of Syria, possibly in Damascus, son of a Julius Marinus a local Roman citizen, possibly of some importance. The name of
his mother is unknown, but his brother was Marcus Julius Philippus, later the Roman Emperor known as "Philip the Arab".
</item 1>

<item 2>
Punjab and Haryana High Court
Walia 37 Justice Raj Mohan Singh 57 Justice Jaishree Thakur 59 Justice Amit Rawal 28 Justice Deepak Sibal 36 Justice Hari Pal Verma 24 Justice Anupinder Singh
Grewal 56 Justice Dr. Shekher Dhawan 38 Justice P.B. Bajanthri 18 Justice Ramendra Jain 27 Justice Harminder Singh Madaan 65 Justice Raj Shekhar Attri 62
Justice Gurvinder Singh Gill 54 Justice Arvind Singh Sangwan 67 Justice Rajbir Sehrawat 39 Justice Anil Kshetarpal 41 Justice Avneesh Jhingan 42 Justice Mahabir
Singh Sindhu 64 Justice Sudhir Mittal 66
</item 2>

<item 3>
Khwaja Abdul Ghani
Khwaja Abdul Ghani was the second son of Khwaja Alimullah, who consolidated the Khwaja family estate to become the first Nawab of the family. He inherited the
estate from his father, which included the French "kuthi" at Kumartuli bought by Alimullah in 1830, the Shahbag garden bought by Alimullah from Griffith Cook, a
British Justice in 1840. His mother was Zinat Begum. Alimullah had 8 other wives and 15 other children.
</item 3>

<item 4>
Punjab, Pakistan
Maharaja Ranjit Singh's death in the summer of 1839 brought political chaos and the subsequent battles of succession and the bloody infighting between the
factions at court weakened the state. Relationships with neighbouring British territories then broke down, starting the First Anglo-Sikh War; this led to a
British official being resident in Lahore and the annexation in 1849 of territory south of the Satluj to British India. After the Second Anglo-Sikh War in 1849,
the Sikh Empire became the last territory to be merged into British India. In Jhelum 35 British soldiers of HM XXIV regiment were killed by the local resistance
during the Indian Rebellion of 1857.[citation needed]
</item 4>

<item 5>
Liu Ju
Liu Ju (; 128–91 BC), formally known as Crown Prince Wei (衛太子) and posthumously as Crown Prince Li (戾太子, literally "the Unrepentant Crown Prince") was a Western
Han Dynasty crown prince. He was the eldest son and the heir apparent to his father, Emperor Wu of Han, until his death at age 38 during the political turmoil
in 91 BC. Contrary to his less-than-flattering posthumous name, Liu Ju was generally regarded by historians as a well-mannered, benevolent, morally upright man
who, by circumstances out of his control, was forced into an uprising against his father's army and died as a consequence of the rebellion.
</item 5>

<item 6>
List of chief ministers of Punjab (India)
The first chief minister of the newly re-configured state was Giani Gurmukh Singh Musafir who led a Congress government from the Vidhan Parishad, one of only
two to have done so. In the 1967 elections, he was voted out of power in favour of the Akali Das Sant Fateh Singh Group whose leader Gurnam Singh became the
first non-Congress chief minister. Gurnam Singh's government was succeeded by three short - lived Akali Dal governments -- Lachhman Singh Gill's government for
less than a year and for a little more than a year under the returning Gurnam Singh and Parkash Singh Badal. After 272 days under President's rule, the Congress
party returned to power under future President Zail Singh. In 1977, Parkash Singh Badal became the chief minister for the second time. Darbara Singh became
chief minister in 1980 and remained in office for three years before a long period under President's rule.
</item 6>

<item 7>
Gurdwara Guru ka Bagh
About three kilometers east of Takht Sri Harmandir Sahib is where Guru Tegh Bahadur first alighted in a garden (bagh) belonging to Nawabs Rahim Bakhsh and Karim
Bakhsh, nobles of Patna, and where the sangat of Patna along with the young Guru Gobind Singh came out to receive him back from his four-year-long odyssey. A
shrine commemorative of the first meeting of Tegh Bahadur and Gobind Singh was established here. Its present building was constructed during the 1970s and
1980s. An old well which is still in use and a dried stump of the Imli tree under which the sangat met Guru Tegh Bahadur still exists.
</item 7>

<item 8>
Indian Rebellion of 1857
In the Punjab, the Sikh princes crucially helped the British by providing both soldiers and support. The large princely states, Hyderabad, Mysore, Travancore,
and Kashmir, as well as the smaller ones of Rajputana, did not join the rebellion, serving the British, in the Governor - General Lord Canning's words, as
``breakwaters in a storm. ''
</item 8>

<item 9>
Geng Jimao
Geng Jimao or Keng Chi-mao (; died 1671) was a Chinese prince and military leader, inheriting the title of "Jingnan Prince" (Jingnan wang [靖南王] meaning "Prince
who pacifies the South") from his father Geng Zhongming, along with his lands, and passing it on, in his turn to his son Geng Jingzhong.
</item 9>

<item 10>
Julia the Younger
Julia the Younger was not a member of the Julian gens by birth: being the daughter of Marcus Vipsanius Agrippa made her a "Vipsania Agrippina" by birth,
although there are no contemporary sources that show that that name was ever used for her. She came to belong to the household of the Julio-Claudian dynasty as
she was raised and instructed by her maternal grandfather Augustus. Further, Augustus adopted Tiberius as his son (and heir), while Tiberius was remarried to
Julia the Elder. Augustus became something of a "paternal" grandfather to Julia the Elder's children, too, including Julia the Younger. A "formal" adoption "in
the family of the Caesars" among the offspring of Agrippa and Julia the Elder is however only recorded regarding Vipsania Julia's brothers Gaius Vipsanius
Agrippa—hence Gaius Julius Caesar—and Lucius Vipsanius Agrippa—hence Lucius Julius Caesar.
</item 10>

<item 11>
Zhang Yaoling
Zhang Yaoling was the oldest son of his father Zhang Chonghua (Duke Jinglie) and therefore was designated his heir apparent. When Zhang Chonghua died in 353, he
succeeded Zhang Chonghua as the ruler of Former Liang (with the title Duke of Xiping), but actual power was in the hands of his uncle, Zhang Zuo the Marquess of
Changning. In early 354, Zhang Zuo, who had carried on an affair with Zhang Chonghua's mother Princess Dowager Ma, gained her support to take over as ruler, and
Zhang Yaoling was demoted to the title of Marquess of Liangning.
</item 11>

<item 12>
Indian Rebellion of 1857
In the Punjab, the Sikhs crucially helped the British by providing both soldiers and support. The large princely states (Hyderabad, Mysore, Travancore, and
Kashmir), as well as the smaller ones of Rajputana, did not join the rebellion, serving the British, in the words of Governor - General Lord Canning, as
``breakwaters in a storm. ''
</item 12>

<item 13>
Niels Juel
Niels Juel was born the son of Erik Juel and Sophie Sehested, both of whom were descended from Danish nobility, who lived in Jutland where the father had a
career as a local functionary and judge. He was the brother of the diplomat Jens Juel (1631–1700). Niels Juel was born in Christiania, Norway, where his family
sought refuge during the 1627 invasion of Jutland during the Thirty Years' War, while his father took part in the defense of the country at home. The following
year after the occupation had ended, the family was reunited in Jutland. From 1635 to 1642, Juel was brought up by his aunt Karen Sehested (1606–1672) at the
Stenalt estate near Randers.
</item 13>

<item 14>
Punjab, Pakistan
The major and native language spoken in the Punjab is Punjabi (which is written in a Shahmukhi script in Pakistan) and Punjabis comprise the largest ethnic
group in country. Punjabi is the provincial language of Punjab. There is not a single district in the province where Punjabi language is mother-tongue of less
than 89% of population. The language is not given any official recognition in the Constitution of Pakistan at the national level. Punjabis themselves are a
heterogeneous group comprising different tribes, clans (Urdu: برادری‎) and communities. In Pakistani Punjab these tribes have more to do with traditional
occupations such as blacksmiths or artisans as opposed to rigid social stratifications. Punjabi dialects spoken in the province include Majhi (Standard),
Saraiki and Hindko. Saraiki is mostly spoken in south Punjab, and Pashto, spoken in some parts of north west Punjab, especially in Attock District and Mianwali
District.
</item 14>

<item 15>
Jujhar Singh
Sahibzada Jujhar Singh (14 March 1691 – 22 December 1705), the second son of Guru Gobind Singh, was born to Mata Jito at Anandpur Sahib. This event is now
celebrated on April 9 each year according to the Nanakshahi Calendar).
</item 15>

<item 16>
Son of India (1962 film)
Son of India is a Bollywood film of 1962. The film was written and directed by the leading Director of those days- Mehboob Khan. The film had the leading cast
including Kamaljit, Simi Garewal, Sajid Khan, Jayant and Kumkum. The music of this film is by Naushad and the lyrics by Shakeel Badayuni. The movie is still
remembered for its melodious music even after such a long span of time. One of the patriotic songs especially for the children- "Nanha Munna Rahi Hoon Desh Ka
Sipahi Hoon" became quite popular. The film was a box office bomb.
</item 16>

<item 17>
Punjab, Pakistan
The Punjabis followed a diverse plethora of faiths, mainly comprising Hinduism[citation needed] , when the Muslim Umayyad army led by Muhammad bin Qasim
conquered Sindh and Southern Punjab in 712, by defeating Raja Dahir. The Umayyad Caliphate was the second Islamic caliphate established after the death of
Muhammad. It was ruled by the Umayyad dynasty, whose name derives from Umayya ibn Abd Shams, the great-grandfather of the first Umayyad caliph. Although the
Umayyad family originally came from the city of Mecca, their capital was Damascus. Muhammad bin Qasim was the first to bring message of Islam to the population
of Punjab.[citation needed] Punjab was part of different Muslim Empires consisting of Afghans and Turkic peoples in co-operation with local Punjabi tribes and
others.[citation needed] In the 11th century, during the reign of Mahmud of Ghazni, the province became an important centre with Lahore as its second
capital[citation needed] of the Ghaznavid Empire based out of Afghanistan.
</item 17>

<item 18>
List of chief ministers of Punjab (India)
A brief interlude under Surjit Singh Barnala followed, after which three Congress - led governments took office -- led by Beant Singh from 1992 to 1995,
Harcharan Singh Brar from 1995 to 1996 and Rajinder Kaur Bhattal from 1996 to 1997. Upon taking office, Rajinder Kaur Bhattal became the first female chief
minister of Punjab and overall the 8th female chief minister in India.
</item 18>

<item 19>
Gabbar Singh (character)
Danny Denzongpa was the first choice of Gabbar but had to miss out because he was shooting for Dharmatma in Afghanistan. Amjad Khan was almost dropped from the
project because Javed Akhtar found his voice too weak for Gabbar Singh's role but was later convinced. For his preparation for the role Amjad read Abhishapth
Chambal, a book on Chambal dacoits written by Taroon Kumar Bhaduri (actress Jaya Bhaduri's father). Sanjeev Kumar also wanted to play the role of Gabbar Singh,
but Salim - Javed ``felt he had the audience's sympathy through roles he'd done before; Gabbar had to be completely hateful. ''
</item 19>

<item 20>
Adhai Din Ka Jhonpra
The original building was partially destroyed and converted into a mosque by Qutb - ud - Din - Aibak of Delhi in the late 12th century. According to a local
legend, after defeating Vigraharaja's nephew Prithviraja III in the Second Battle of Tarain, Muhammad Ghori passed through Ajmer. There, he saw the magnificent
temples, and ordered his slave general Qutb - ud - Din - Aibak to destroy them, and construct a mosque -- all within 60 hours (that is, ​ 2 ⁄ days). The
artisans could not build a complete mosque in 60 hours time, but constructed a brick screen wall where Ghori could offer prayers. By the end of the century, a
complete mosque was built.
</item 20>
=== END ITEM id=0e3377b15c55e8a4 ===

=== ITEM id=2efa019471a6635b ===
Gold sentences and facts:
Sentence 0: Prince Alexander Golitzen (Golitsyn), (Moscow, February 28, 1908San Diego, July 26, 2005) was a Russian-born American production designer who oversaw art direction on more than 300 movies.
  Fact 0.0: Prince Alexander Golitzen (Golitsyn) was born in Moscow on February 28, 1908.
  Fact 0.1: Prince Alexander Golitzen (Golitsyn) died in San Diego on July 26, 2005.
  Fact 0.2: Prince Alexander Golitzen (Golitsyn) was a Russian-born American production designer.
  Fact 0.3: Prince Alexander Golitzen (Golitsyn) oversaw art direction on more than 300 movies.
Sentence 1: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 1.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 1.1: Papa Roach was formed in 1993.
  Fact 1.2: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix.
  Fact 1.3: The original lineup of Papa Roach consisted of guitarist Jerry Horton.
  Fact 1.4: The original lineup of Papa Roach consisted of drummer Dave Buckner.
  Fact 1.5: The original lineup of Papa Roach consisted of bassist Will James.
  Fact 1.6: The original lineup of Papa Roach consisted of trombonist Ben Luther.
Sentence 2: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 2.0: San Diego had a population of 1,307,402 according to the 2010 census.
  Fact 2.1: San Diego's administrative city has a land area of 372.1 square miles (963.7 km2).
  Fact 2.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 2.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 2.4: The urban area of San Diego is the third-largest urban area in California, after the Los Angeles and San Francisco metropolitan areas.
  Fact 2.5: The Los Angeles and San Francisco metropolitan areas, along with the Riverside–San Bernardino area, form the California metropolitan areas larger than the San Diego metropolitan area.
  Fact 2.6: The California metropolitan areas larger than the San Diego metropolitan area had a total population of 3,095,313 at the 2010 census.
Sentence 3: "Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in 2005. A "clean" remix of the song called "Getting Away With... (Gran Turismo 4 Vrenna/Walsh Remix)" was featured in "Gran Turismo 4"; it was a bit faster, had the heavily distorted guitars toned down, and had a backing whisper of the words "getting away" instead of "..with murder".
  Fact 3.0: "Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder".
  Fact 3.1: The song "Getting Away with Murder" shows the band's new sound.
  Fact 3.2: The sound of "Getting Away with Murder" is hard rock instead of the band's previous nu metal sound.
  Fact 3.3: The song "Getting Away with Murder" features no rapping at all, unlike Papa Roach's previous singles.
  Fact 3.4: The video for "Getting Away with Murder" is performance-based.
  Fact 3.5: The video shows the band playing in a Stock Exchange Hall with references filled with fans.
  Fact 3.6: The video includes sexual imagery.
  Fact 3.7: Lead singer Jacoby Shaddix described the video as "stocks and bondage" in an MTV2 interview.
  Fact 3.8: The video for "Getting Away with Murder" was directed by Motion Theory.
  Fact 3.9: "Getting Away with Murder" is the former theme song for "WWE Tough Enough".
  Fact 3.10: "Getting Away with Murder" was featured in the 2004 video game "".
  Fact 3.11: "Getting Away with Murder" was featured in the video game "MX vs. ATV Unleashed" in 2005.
  Fact 3.12: A "clean" remix of the song called "Getting Away With... (Gran Turismo 4 Vrenna/Walsh Remix)" was featured in "Gran Turismo 4".
  Fact 3.13: The Gran Turismo 4 remix was a bit faster than the original.
  Fact 3.14: The Gran Turismo 4 remix had the heavily distorted guitars toned down.
  Fact 3.15: The Gran Turismo 4 remix had a backing whisper of the words "getting away" instead of "..with murder".

Retrieved items:
<item 1>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 1>

<item 2>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 2>

<item 3>
Papa Roach
Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry
Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
</item 3>

<item 4>
Fresno, California
The population of Fresno grew from a 1960 census population of 134,000 to a 2000 census population of 428,000. With a census - estimated 2017 population of
527,438, Fresno is the fifth-most populous city in California, the most populous city in the Central Valley, the most populous inland city in California, and
the 34th-most populous city in the nation.
</item 4>

<item 5>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 5>

<item 6>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 6>

<item 7>
Infest (album)
Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and
became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping
and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a
Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to
date.
</item 7>

<item 8>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 8>

<item 9>
San Diego
As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400
people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9
people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino,
2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai).
</item 9>

<item 10>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 10>
=== END ITEM id=2efa019471a6635b ===

=== ITEM id=dc51bd73ff1d7656 ===
Gold sentences and facts:
Sentence 0: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 0.0: Pulaski High School is a public high school in Pulaski, Wisconsin.
  Fact 0.1: Pulaski High School is in Brown County, Wisconsin.
  Fact 0.2: The Pulaski High School district also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 0.3: Pulaski High School serves students in grades 9 through 12.
  Fact 0.4: Pulaski High School's mascot is the Red Raider.
Sentence 1: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 1.0: Quinn was born in Green Bay, Wisconsin.
  Fact 1.1: Quinn was a realtor.
  Fact 1.2: Quinn served on the Green Bay Common Council.
  Fact 1.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 1.4: Quinn served on the local Board of Education.
  Fact 1.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 1.6: Quinn was a Republican.
Sentence 2: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 2.0: John C. Petersen was born on November 2, 1842.
  Fact 2.1: John C. Petersen died on July 10, 1887.
  Fact 2.2: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 2.3: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 2.4: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 2.5: John C. Petersen was re-elected the next year as a 'Greenback Democrat'.
  Fact 2.6: John C. Petersen was opposed by a Democrat in that re-election.
Sentence 3: KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music Network", originating from KSJN in Minneapolis/St. Paul.
  Fact 3.0: KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota.
  Fact 3.1: KRSU is owned by Minnesota Public Radio (MPR).
  Fact 3.2: KRSU airs MPR's 'Classical Music Network'.
  Fact 3.3: The Classical Music Network originates from KSJN in Minneapolis/St. Paul.

Retrieved items:
<item 1>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 1>

<item 2>
KRSU (FM)
KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music
Network", originating from KSJN in Minneapolis/St. Paul.
</item 2>

<item 3>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 3>

<item 4>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 4>

<item 5>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 5>

<item 6>
KPSD-FM
KPSD-FM (97.1 FM) is a radio station licensed to Eagle Butte, South Dakota. The station is owned by the South Dakota Bureau of Information and
Telecommunication, and is an affiliate of South Dakota Public Broadcasting's radio network.
</item 6>

<item 7>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 7>

<item 8>
KINT-FM
KINT-FM (93.9 FM) is licensed to serve El Paso, Texas. The station is currently owned by Entravision Communications. The station is airing a format called "La
Suavecita", licensed to El Paso. Its studio facilities are located on North Mesa Street/Highway 20 in northwest El Paso, and its transmitter is located atop the
Franklin Mountains in the El Paso city limits.
</item 8>

<item 9>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 9>

<item 10>
CKSY-FM
CKSY-FM is a radio station located in Chatham-Kent, Ontario. Owned by Blackburn Radio, the station broadcasts an adult contemporary format on 94.3 FM. CKSY is
co-owned with adult-hits station CKUE-FM and country-formatted CFCO-AM-FM.
</item 10>
=== END ITEM id=dc51bd73ff1d7656 ===

=== ITEM id=bf76d0619bb3598a ===
Gold sentences and facts:
Sentence 0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 0.0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice
  Fact 0.1: Tito's 1968 offer to Dubček applied if Dubček needed help in facing down the Soviets
  Fact 0.2: In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović
  Fact 0.3: Tito removed Gošnjak and Hamović in the aftermath of the invasion of Czechoslovakia
  Fact 0.4: Tito removed Gošnjak and Hamović due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia
Sentence 1: The 1939 German ultimatum to Lithuania was an oral ultimatum which Joachim von Ribbentrop, Foreign Minister of Nazi Germany, presented to Juozas Urbšys, Foreign Minister of Lithuania on 20 March 1939. The Germans demanded that Lithuania give up the Klaipėda Region (also known as the Memel Territory) which had been detached from Germany after World War I, or the Wehrmacht would invade Lithuania. The Lithuanians had been expecting the demand after years of rising tension between Lithuania and Germany, increasing pro-Nazi propaganda in the region, and continued German expansion. It was issued just five days after the Nazi occupation of Czechoslovakia. The 1924 Klaipėda Convention had guaranteed the protection of the status quo in the region, but the four signatories to that convention did not offer any material assistance. The United Kingdom and France followed a policy of appeasement, while Italy and Japan openly supported Germany, and Lithuania was forced to accept the ultimatum on 22 March. It proved to be the last territorial acquisition for Germany before World War II, producing a major downturn in Lithuania's economy and escalating pre-war tensions for Europe as a whole.
  Fact 1.0: The 1939 German ultimatum to Lithuania was an oral ultimatum
  Fact 1.1: Joachim von Ribbentrop, Foreign Minister of Nazi Germany, presented the 1939 ultimatum to Juozas Urbšys, Foreign Minister of Lithuania
  Fact 1.2: The 1939 German ultimatum was presented on 20 March 1939
  Fact 1.3: The Germans demanded that Lithuania give up the Klaipėda Region (also known as the Memel Territory)
  Fact 1.4: The Klaipėda Region had been detached from Germany after World War I
  Fact 1.5: The Wehrmacht would invade Lithuania if Lithuania refused the demand
  Fact 1.6: The Lithuanians had been expecting the demand after years of rising tension between Lithuania and Germany
  Fact 1.7: Tension had been rising due to increasing pro-Nazi propaganda in the region
  Fact 1.8: Tension had been rising due to continued German expansion
  Fact 1.9: The ultimatum was issued just five days after the Nazi occupation of Czechoslovakia
  Fact 1.10: The 1924 Klaipėda Convention had guaranteed the protection of the status quo in the region
  Fact 1.11: The four signatories to the 1924 Klaipėda Convention did not offer any material assistance
  Fact 1.12: The United Kingdom and France followed a policy of appeasement
  Fact 1.13: Italy and Japan openly supported Germany
  Fact 1.14: Lithuania was forced to accept the ultimatum on 22 March
  Fact 1.15: The 1939 German ultimatum was the last territorial acquisition for Germany before World War II
  Fact 1.16: The 1939 German ultimatum produced a major downturn in Lithuania's economy
  Fact 1.17: The 1939 German ultimatum escalated pre-war tensions for Europe as a whole
Sentence 2: The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003), later Serbia and Montenegro (2003–2006).
  Fact 2.0: The word 'Slavs' was used in the national anthem of the Slovak Republic (1939–1945)
  Fact 2.1: The word 'Slavs' was used in the national anthem of Yugoslavia (1943–1992)
  Fact 2.2: The word 'Slavs' was used in the national anthem of the Federal Republic of Yugoslavia (1992–2003)
  Fact 2.3: The word 'Slavs' was used in the national anthem of Serbia and Montenegro (2003–2006), which later succeeded the Federal Republic of Yugoslavia
Sentence 3: Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
  Fact 3.0: The army is currently divided into the Regular Army, the Army Reserve, and the Army National Guard
  Fact 3.1: The army is divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor
  Fact 3.2: Before 1903, members of the National Guard were considered state soldiers unless federalized (activated) by the President
  Fact 3.3: Since the Militia Act of 1903, all National Guard soldiers have held dual status
  Fact 3.4: Under dual status, National Guardsmen serve under the authority of the governor of their state or territory
  Fact 3.5: Under dual status, when activated, National Guardsmen serve as a reserve of the U.S. Army under the authority of the President

Retrieved items:
<item 1>
Declarations of war during World War II
1941 - 06 - 22 Nazi Germany Italy Romania Soviet Union A timed - declaration of war was given by Germany at the time of the attack Invasion
</item 1>

<item 2>
Battle of Gnila Lipa
The Battle of Gnila Lipa took place early in the World War I on 29–30 August 1914, when the Imperial Russian Army invaded Galicia and engaged the defending
Austro-Hungarian Army. It was part of a larger series of battles known collectively as the Battle of Galicia. The battle ended in a defeat of the
Austro-Hungarian forces.
</item 2>

<item 3>
Josip Broz Tito
In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April
1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to
respond to a similar invasion of Yugoslavia.
</item 3>

<item 4>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 4>

<item 5>
Slavs
The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003),
later Serbia and Montenegro (2003–2006).
</item 5>

<item 6>
Soviet Union in World War II
Germany invaded Poland on 1 September 1939. Joseph Stalin waited until 17 September before launching his own invasion of Poland. Part of southeastern (Karelia)
and the Salla region of Finland were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania,
and parts of Romania (Bessarabia, Northern Bukovina and the Hertza region). It was only in 1989 that the Soviet Union admitted the existence of the secret
protocol of the Nazi - Soviet pact regarding the planned divisions of these territories. The invasion of Bukovina violated the Molotov - Ribbentrop Pact, as it
went beyond the Soviet sphere agreed with the Axis.
</item 6>

<item 7>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 7>

<item 8>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 8>

<item 9>
Battle of Domstadtl
The Battle of Domstadtl, also spelled Domstadt, Czech Domašov, was a battle between Habsburg Monarchy and Kingdom of Prussia at a Moravian village Domašov nad
Bystřicí during the Third Silesian War (part of the Seven Years' War) on 30 June 1758, preceded by a minor clash at Guntramovice (Gundersdorf) on 28 June.
Austrians under the command of Major General Ernst Gideon von Laudon and Major General Joseph von Siskovits attacked and destroyed a supply convoy bound for the
Prussian army besieging Olomouc (Olmütz). The Austrian victory saved the city and the Prussian King Frederick the Great was forced to leave Moravia.
</item 9>

<item 10>
Czech Republic
Czechoslovakia remained the only democracy in this part of Europe in the interwar period. However, the Czech part of Czechoslovakia was occupied by Germany in
World War II, while the Slovak region became the Slovak Republic; Czechoslovakia was liberated in 1945 by the armies of the Soviet Union and the United States.
The Czech country lost the majority of its German - speaking inhabitants after they were expelled following the war. The Communist Party of Czechoslovakia won
the 1946 elections and after the 1948 coup d'état, Czechoslovakia became a one - party communist state under Soviet influence. In 1968, increasing
dissatisfaction with the regime culminated in a reform movement known as the Prague Spring, which ended in a Soviet - led invasion. Czechoslovakia remained
occupied until the 1989 Velvet Revolution, when the communist regime collapsed and market economy was reintroduced. On 1 January 1993, Czechoslovakia peacefully
dissolved, with its constituent states becoming the independent states of the Czech Republic and Slovakia. The Czech Republic joined NATO in 1999 and the EU in
2004.
</item 10>
=== END ITEM id=bf76d0619bb3598a ===

=== ITEM id=2defc411d146286f ===
Gold sentences and facts:
Sentence 0: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 0.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 0.1: The population of Forest Acres was 10,361 at the 2010 census.
  Fact 0.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 1: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 1.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 1.1: WWNQ serves the Columbia, South Carolina market.
  Fact 1.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 1.3: WWNQ broadcasts a country music format.
  Fact 1.4: WWNQ's format is branded as 94.3 The Dude.
Sentence 2: Sectional tensions had long existed between the states located north of the Mason–Dixon line and those south of it, primarily centered on the "peculiar institution" of slavery and the ability of states to overrule the decisions of the national government. During the 1840s and 1850s, conflicts between the two sides became progressively more violent. After the election of Abraham Lincoln in 1860 (who southerners thought would work to end slavery) states in the South seceded from the United States, beginning with South Carolina in late 1860. On April 12, 1861, forces of the South (known as the Confederate States of America or simply the Confederacy) opened fire on Fort Sumter, whose garrison was loyal to the Union.
  Fact 2.0: Sectional tensions long existed between the states north of the Mason–Dixon line and those south of it.
  Fact 2.1: The sectional tensions were primarily centered on the 'peculiar institution' of slavery.
  Fact 2.2: The sectional tensions were also centered on the ability of states to overrule the decisions of the national government.
  Fact 2.3: During the 1840s and 1850s, conflicts between the two sides became progressively more violent.
  Fact 2.4: Southerners thought Abraham Lincoln, elected in 1860, would work to end slavery.
  Fact 2.5: After Abraham Lincoln's election in 1860, states in the South seceded from the United States.
  Fact 2.6: South Carolina was the first state to secede, in late 1860.
  Fact 2.7: On April 12, 1861, forces of the South (known as the Confederate States of America or simply the Confederacy) opened fire on Fort Sumter.
  Fact 2.8: The garrison of Fort Sumter was loyal to the Union.
Sentence 3: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 3.0: Charleston lost the status of state capital to Columbia in 1786.
  Fact 3.1: Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 3.2: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 3.3: The cotton gin made short-staple cotton profitable.
  Fact 3.4: Short-staple cotton was more easily grown in the upland areas.
  Fact 3.5: Cotton quickly became South Carolina's major export commodity.
  Fact 3.6: The Piedmont region was developed into cotton plantations.
  Fact 3.7: The sea islands and Lowcountry were already devoted to cotton plantations.
  Fact 3.8: Slaves were the primary labor force within Charleston.
  Fact 3.9: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.

Retrieved items:
<item 1>
Military history of the United States
Sectional tensions had long existed between the states located north of the Mason–Dixon line and those south of it, primarily centered on the "peculiar
institution" of slavery and the ability of states to overrule the decisions of the national government. During the 1840s and 1850s, conflicts between the two
sides became progressively more violent. After the election of Abraham Lincoln in 1860 (who southerners thought would work to end slavery) states in the South
seceded from the United States, beginning with South Carolina in late 1860. On April 12, 1861, forces of the South (known as the Confederate States of America
or simply the Confederacy) opened fire on Fort Sumter, whose garrison was loyal to the Union.
</item 1>

<item 2>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 2>

<item 3>
Tennessee
Tennessee was admitted to the Union on June 1, 1796 as the 16th state. It was the first state created from territory under the jurisdiction of the United States
federal government. Apart from the former Thirteen Colonies only Vermont and Kentucky predate Tennessee's statehood, and neither was ever a federal territory.
The state boundaries, according to the Constitution of the State of Tennessee, Article I, Section 31, stated that the beginning point for identifying the
boundary was the extreme height of the Stone Mountain, at the place where the line of Virginia intersects it, and basically ran the extreme heights of mountain
chains through the Appalachian Mountains separating North Carolina from Tennessee past the Indian towns of Cowee and Old Chota, thence along the main ridge of
the said mountain (Unicoi Mountain) to the southern boundary of the state; all the territory, lands and waters lying west of said line are included in the
boundaries and limits of the newly formed state of Tennessee. Part of the provision also stated that the limits and jurisdiction of the state would include
future land acquisition, referencing possible land trade with other states, or the acquisition of territory from west of the Mississippi River.
</item 3>

<item 4>
Tennessee
The state of Tennessee is rooted in the Watauga Association, a 1772 frontier pact generally regarded as the first constitutional government west of the
Appalachians. What is now Tennessee was initially part of North Carolina, and later part of the Southwest Territory. Tennessee was admitted to the Union as the
16th state on June 1, 1796. Tennessee was the last state to leave the Union and join the Confederacy at the outbreak of the U.S. Civil War in 1861. Occupied by
Union forces from 1862, it was the first state to be readmitted to the Union at the end of the war.
</item 4>

<item 5>
Confederate Arizona
Confederate Arizona, commonly referred to as Arizona Territory, and officially the Territory of Arizona, was a territory claimed by the Confederate States of
America during the American Civil War, between 1861 and 1865. Delegates to secession conventions had voted in March 1861 to secede from the New Mexico Territory
and the United States, and seek to join the Confederacy. It consisted of the portion of the New Mexico Territory south of the 34th parallel, including parts of
the modern states of New Mexico and Arizona. Its capital was Mesilla along the southern border. The Confederate territory overlapped the Arizona Territory later
established by the Union government in 1863.
</item 5>

<item 6>
List of capitals in the United States
Washington, D.C. is the current federal capital city of the United States, as it has been since 1800. Each U.S. state has its own capital city, as do many of
its Insular areas. Historically, most states have not changed their capital city since becoming a state, but the capital cities of their respective preceding
colonies, territories, kingdoms, and republics typically changed multiple times. There have also been other governments within the current borders of the United
States with their own capitals, such as the Republic of Texas, Native American nations, and other unrecognized governments.
</item 6>

<item 7>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 7>

<item 8>
History of Georgia (U.S. state)
Georgia has had five different capitals in its history. The first was Savannah, the seat of government during British colonial rule, followed by Augusta,
Louisville, Milledgeville, and Atlanta, the capital city from 1868 to the present day. The state legislature has gathered for official meetings in other places,
most often in Macon and especially during the American Civil War.
</item 8>

<item 9>
American Civil War
Eight remaining slave states continued to reject calls for secession. Outgoing Democratic President James Buchanan and the incoming Republicans rejected
secession as illegal. Lincoln's March 4, 1861, inaugural address declared that his administration would not initiate a civil war. Speaking directly to the
``Southern States '', he attempted to calm their fears of any threats to slavery, reaffirming,`` I have no purpose, directly or indirectly to interfere with the
institution of slavery in the United States where it exists. I believe I have no lawful right to do so, and I have no inclination to do so.'' After Confederate
forces seized numerous federal forts within territory claimed by the Confederacy, efforts at compromise failed and both sides prepared for war. The Confederates
assumed that European countries were so dependent on ``King Cotton ''that they would intervene, but none did, and none recognized the new Confederate States of
America.
</item 9>

<item 10>
Southeast Library
Southeast Library's building was designed by master architect Ralph Rapson and originally functioned as a credit union for university and state employees. It
opened as a library in 1967. The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December
29, 1966. It opened as the new Southeast Library on December 26, 1967.
</item 10>
=== END ITEM id=2defc411d146286f ===

=== ITEM id=395bad9a61fc55b0 ===
Gold sentences and facts:
Sentence 0: The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
  Fact 0.0: St. Peter's Basilica is also known as the Papal Basilica of St. Peter in the Vatican.
  Fact 0.1: The Italian name of St. Peter's Basilica is Basilica Papale di San Pietro in Vaticano.
  Fact 0.2: The Latin name of St. Peter's Basilica is Basilica Sancti Petri.
  Fact 0.3: St. Peter's Basilica is an Italian Renaissance church.
  Fact 0.4: St. Peter's Basilica is located in Vatican City.
  Fact 0.5: Vatican City is the papal enclave within the city of Rome.
Sentence 1: The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
  Fact 1.0: Marchese Camillo Serafini held the post of Governor of Vatican City from the foundation of the state in 1929 until his death in 1952.
  Fact 1.1: The Italian name of the post of Governor of Vatican City is Governatore dello Stato della Città del Vaticano.
  Fact 1.2: No successor was appointed to the post of Governor of Vatican City.
  Fact 1.3: The post of Governor of Vatican City was not mentioned in the Fundamental Law of Vatican City State.
  Fact 1.4: Pope John Paul II issued the Fundamental Law of Vatican City State on 26 November 2000.
  Fact 1.5: The Fundamental Law of Vatican City State entered into force on 22 February 2001.
Sentence 2: San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick, with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which lies before its façade.
  Fact 2.0: San Pietro in Ciel d'Oro is a Roman Catholic basilica.
  Fact 2.1: San Pietro in Ciel d'Oro is a former cathedral of the Augustinians.
  Fact 2.2: San Pietro in Ciel d'Oro is located in Pavia, Italy, in the Lombardy region.
  Fact 2.3: The name San Pietro in Ciel d'Oro is Italian for 'Saint Peter in Golden Sky'.
  Fact 2.4: The name of San Pietro in Ciel d'Oro refers to the mosaics of gold leaf behind glass tesserae that decorate the ceiling of the apse.
  Fact 2.5: The plain exterior of San Pietro in Ciel d'Oro is of brick.
  Fact 2.6: The exterior of San Pietro in Ciel d'Oro has sandstone quoins and window framing.
  Fact 2.7: The paving of the church floor of San Pietro in Ciel d'Oro is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro.
  Fact 2.8: Piazza San Pietro in Ciel d'Oro lies before the façade of San Pietro in Ciel d'Oro.

Retrieved items:
<item 1>
Mantua Cathedral
Mantua Cathedral () in Mantua, Lombardy, northern Italy, is a Roman Catholic cathedral dedicated to Saint Peter. It is the seat of the Bishop of Mantua.
</item 1>

<item 2>
Sant'Eustachio
Sant'Eustachio is a Roman Catholic titular church and minor basilica in Rome, named for the martyr Saint Eustace. It is located on Via di Sant'Eustachio in the
rione Sant'Eustachio, a block west of the Pantheon and via della Rotonda, and a block east of Sant'Ivo alla Sapienza and the Via della Dogana Vecchia.
</item 2>

<item 3>
St. Peter's Basilica
The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti
Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
</item 3>

<item 4>
Foligno Cathedral
Foligno Cathedral () is a Roman Catholic cathedral situated on the Piazza della Repubblica in the center of Foligno, Italy. The cathedral, built on the site of
an earlier basilica, is dedicated to the patron saint of the city, the martyr Felician of Foligno (San Feliciano), who was buried here in 251 AD. It is the seat
of the Bishop of Foligno.
</item 4>

<item 5>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 5>

<item 6>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 6>

<item 7>
San Pietro a Ovile, Siena
San Pietro a Ovile is a medieval Roman Catholic church located in Via del Giglio in Siena, Region of Tuscany, Italy.
</item 7>

<item 8>
Statue of Pope Clement X
The Statue of Pope Clement X is one of the final sculptural works executed by the Italian artist Gian Lorenzo Bernini. It depicts Pope Clement X in the act of
benediction, and is housed in the Galleria Nazionale d'Arte Antica in the Palazzo Barberini, Rome.
</item 8>

<item 9>
St. Peter's Basilica
Old St. Peter's Basilica was the 4th - century church begun by the Emperor Constantine the Great between 319 and 333 AD. It was of typical basilical form, a
wide nave and two aisles on each side and an apsidal end, with the addition of a transept or bema, giving the building the shape of a tau cross. It was over
103.6 metres (340 ft) long, and the entrance was preceded by a large colonnaded atrium. This church had been built over the small shrine believed to mark the
burial place of St. Peter. It contained a very large number of burials and memorials, including those of most of the popes from St. Peter to the 15th century.
Like all of the earliest churches in Rome, both this church and its successor had the entrance to the east and the apse at the west end of the building. Since
the construction of the current basilica, the name Old St. Peter's Basilica has been used for its predecessor to distinguish the two buildings.
</item 9>

<item 10>
San Pietro, Modena
The Monastery and Church of San Pietro (St Peter) is a building complex located on Via San Pietro in central Modena, Italy. The site still hosts an active
Benedictine monastery, and the temple now serves as a parish church.
</item 10>

<item 11>
Alatri Cathedral
Alatri Cathedral, otherwise the Basilica of Saint Paul (; "Basilica concattedrale di San Paolo apostolo"), is a Roman Catholic cathedral in Alatri, Lazio,
Italy, dedicated to Saint Paul. It was formerly the cathedral of the Diocese of Alatri. Since 30 September 1986 it has been a co-cathedral of the Diocese of
Anagni-Alatri. Pope Pius XII declared it a basilica minor on 10 September 1950.
</item 11>

<item 12>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 12>

<item 13>
Rondanini Pietà
The Rondanini Pietà is a marble sculpture that Michelangelo worked on from 1552 until the last days of his life, in 1564. Several sources indicate that there
were actually three versions, with this one being the last. The name Rondanini refers to the fact that the sculpture stood for centuries in the courtyard at the
Palazzo Rondanini in Rome. Certain sources point out that biographer Giorgio Vasari had referred to this Pietà in 1550, suggesting that the first version may
already have been underway at that time. The work is now in the Museum of Rondanini Pietà of Sforza Castle in Milan.
</item 13>

<item 14>
San Francesco al Prato Resurrection
The San Francesco al Prato Resurrection is a painting by the Italian Renaissance painter Pietro Perugino, dating to c. 1499. It is housed in the Pinacoteca
Vaticana, Rome.
</item 14>

<item 15>
Pope Paul VI
In December 2013, Vatican officials approved a supposed miracle that was attributed to the intercession of the late pontiff which was the curing of an unborn
child in California, U.S.A in the 1990s. It was expected that Pope Francis would approve the miracle in the near future, thus, warranting the beatification of
the late pontiff. In February 2014, it was reported that the consulting Vatican theologians to the Congregation for the Causes of Saints recognized the miracle
attributed to the late pontiff.
</item 15>

<item 16>
Old St. Peter's Basilica
St. Peter's Basilica Basilica Sancti Petri 19th - century drawing of St. Peter's Basilica as it is thought to have looked around 1450. The Vatican Obelisk is on
the left, still standing on the spot where it was erected on the orders of the Emperor Caligula in 37 A.D. Basic information Geographic coordinates 41 ° 54 ′ 8
''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ / 41.90222; 12.45333 Coordinates: 41 ° 54 ′ 8 ''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ /
41.90222; 12.45333 Affiliation Roman Catholic Country Papal States Year consecrated c. 360 Ecclesiastical or organizational status Major basilica Architectural
description Architectural style Ancient Roman architecture Groundbreaking 326 - 333 (326 - 333) Completed c. 360 (c. 360)
</item 16>

<item 17>
Dedication of Saints Peter and Paul
The Dedication of the Basilicas of the Apostles Peter and Paul is a feast day on the liturgical calendar of the Catholic Church, which is celebrated on 18
November.
</item 17>

<item 18>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 18>

<item 19>
Mosaic
In the small shrine of San Vittore in ciel d'oro, now a chapel of Sant'Ambrogio, every surface is covered with mosaics from the second half of the 5th century.
Saint Victor is depicted in the center of the golden dome, while figures of saints are shown on the walls before a blue background. The low spandrels give space
for the symbols of the four Evangelists.
</item 19>

<item 20>
San Pietro in Ciel d'Oro
San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in
the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick,
with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which
lies before its façade.
</item 20>
=== END ITEM id=395bad9a61fc55b0 ===
