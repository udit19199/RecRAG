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

=== ITEM id=b5551146c5eb662d ===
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
Punjab, Pakistan
The Punjabis followed a diverse plethora of faiths, mainly comprising Hinduism[citation needed] , when the Muslim Umayyad army led by Muhammad bin Qasim
conquered Sindh and Southern Punjab in 712, by defeating Raja Dahir. The Umayyad Caliphate was the second Islamic caliphate established after the death of
Muhammad. It was ruled by the Umayyad dynasty, whose name derives from Umayya ibn Abd Shams, the great-grandfather of the first Umayyad caliph. Although the
Umayyad family originally came from the city of Mecca, their capital was Damascus. Muhammad bin Qasim was the first to bring message of Islam to the population
of Punjab.[citation needed] Punjab was part of different Muslim Empires consisting of Afghans and Turkic peoples in co-operation with local Punjabi tribes and
others.[citation needed] In the 11th century, during the reign of Mahmud of Ghazni, the province became an important centre with Lahore as its second
capital[citation needed] of the Ghaznavid Empire based out of Afghanistan.
</item 1>

<item 2>
Niels Juel
Niels Juel was born the son of Erik Juel and Sophie Sehested, both of whom were descended from Danish nobility, who lived in Jutland where the father had a
career as a local functionary and judge. He was the brother of the diplomat Jens Juel (1631–1700). Niels Juel was born in Christiania, Norway, where his family
sought refuge during the 1627 invasion of Jutland during the Thirty Years' War, while his father took part in the defense of the country at home. The following
year after the occupation had ended, the family was reunited in Jutland. From 1635 to 1642, Juel was brought up by his aunt Karen Sehested (1606–1672) at the
Stenalt estate near Randers.
</item 2>

<item 3>
Jujhar Singh
Sahibzada Jujhar Singh (14 March 1691 – 22 December 1705), the second son of Guru Gobind Singh, was born to Mata Jito at Anandpur Sahib. This event is now
celebrated on April 9 each year according to the Nanakshahi Calendar).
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
List of chief ministers of Punjab (India)
A brief interlude under Surjit Singh Barnala followed, after which three Congress - led governments took office -- led by Beant Singh from 1992 to 1995,
Harcharan Singh Brar from 1995 to 1996 and Rajinder Kaur Bhattal from 1996 to 1997. Upon taking office, Rajinder Kaur Bhattal became the first female chief
minister of Punjab and overall the 8th female chief minister in India.
</item 5>

<item 6>
Geng Jimao
Geng Jimao or Keng Chi-mao (; died 1671) was a Chinese prince and military leader, inheriting the title of "Jingnan Prince" (Jingnan wang [靖南王] meaning "Prince
who pacifies the South") from his father Geng Zhongming, along with his lands, and passing it on, in his turn to his son Geng Jingzhong.
</item 6>

<item 7>
Xiao Zixian
Xiao Zixian's grandfather was Xiao Daocheng (Emperor Gao of Southern Qi), and his father was Emperor Gao's second son Xiao Ni the Prince of Yuzhang.
</item 7>

<item 8>
Gurdwara Guru ka Bagh
About three kilometers east of Takht Sri Harmandir Sahib is where Guru Tegh Bahadur first alighted in a garden (bagh) belonging to Nawabs Rahim Bakhsh and Karim
Bakhsh, nobles of Patna, and where the sangat of Patna along with the young Guru Gobind Singh came out to receive him back from his four-year-long odyssey. A
shrine commemorative of the first meeting of Tegh Bahadur and Gobind Singh was established here. Its present building was constructed during the 1970s and
1980s. An old well which is still in use and a dried stump of the Imli tree under which the sangat met Guru Tegh Bahadur still exists.
</item 8>

<item 9>
Punjab, Pakistan
The major and native language spoken in the Punjab is Punjabi (which is written in a Shahmukhi script in Pakistan) and Punjabis comprise the largest ethnic
group in country. Punjabi is the provincial language of Punjab. There is not a single district in the province where Punjabi language is mother-tongue of less
than 89% of population. The language is not given any official recognition in the Constitution of Pakistan at the national level. Punjabis themselves are a
heterogeneous group comprising different tribes, clans (Urdu: برادری‎) and communities. In Pakistani Punjab these tribes have more to do with traditional
occupations such as blacksmiths or artisans as opposed to rigid social stratifications. Punjabi dialects spoken in the province include Majhi (Standard),
Saraiki and Hindko. Saraiki is mostly spoken in south Punjab, and Pashto, spoken in some parts of north west Punjab, especially in Attock District and Mianwali
District.
</item 9>

<item 10>
List of chief ministers of Punjab (India)
The first chief minister of the newly re-configured state was Giani Gurmukh Singh Musafir who led a Congress government from the Vidhan Parishad, one of only
two to have done so. In the 1967 elections, he was voted out of power in favour of the Akali Das Sant Fateh Singh Group whose leader Gurnam Singh became the
first non-Congress chief minister. Gurnam Singh's government was succeeded by three short - lived Akali Dal governments -- Lachhman Singh Gill's government for
less than a year and for a little more than a year under the returning Gurnam Singh and Parkash Singh Badal. After 272 days under President's rule, the Congress
party returned to power under future President Zail Singh. In 1977, Parkash Singh Badal became the chief minister for the second time. Darbara Singh became
chief minister in 1980 and remained in office for three years before a long period under President's rule.
</item 10>
=== END ITEM id=b5551146c5eb662d ===

=== ITEM id=f583c1727adcaf23 ===
Gold sentences and facts:
Sentence 0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 0.0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets.
  Fact 0.1: In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović.
  Fact 0.2: Tito removed the generals in the aftermath of the invasion of Czechoslovakia.
  Fact 0.3: Tito removed the generals due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
Sentence 1: Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
  Fact 1.0: The army is currently divided into the Regular Army, the Army Reserve, and the Army National Guard.
  Fact 1.1: The army is also divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor.
  Fact 1.2: Before 1903, members of the National Guard were considered state soldiers unless federalized (i.e., activated) by the President.
  Fact 1.3: Since the Militia Act of 1903, all National Guard soldiers have held dual status.
  Fact 1.4: National Guard soldiers are National Guardsmen under the authority of the governor of their state or territory.
  Fact 1.5: When activated, National Guard soldiers serve as a reserve of the U.S. Army under the authority of the President.
Sentence 2: Several accomplished professional tennis players including Ivan Lendl, Jan Kodeš, Miloslav Mečíř, Hana Mandlíková, Martina Hingis, Martina Navratilova, Jana Novotna, Petra Kvitová and Daniela Hantuchová were born in Czechoslovakia.
  Fact 2.0: Several accomplished professional tennis players were born in Czechoslovakia.
  Fact 2.1: The accomplished professional tennis players born in Czechoslovakia include Ivan Lendl, Jan Kodeš, Miloslav Mečíř, Hana Mandlíková, Martina Hingis, Martina Navratilova, Jana Novotna, Petra Kvitová and Daniela Hantuchová.
Sentence 3: The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003), later Serbia and Montenegro (2003–2006).
  Fact 3.0: The word 'Slavs' was used in the national anthem of the Slovak Republic (1939–1945).
  Fact 3.1: The word 'Slavs' was used in the national anthem of Yugoslavia (1943–1992).
  Fact 3.2: The word 'Slavs' was used in the national anthem of the Federal Republic of Yugoslavia (1992–2003).
  Fact 3.3: The word 'Slavs' was used in the national anthem of later Serbia and Montenegro (2003–2006).

Retrieved items:
<item 1>
Korean War
In contrast, the ROK Army defenders were relatively unprepared and ill-equipped. In South to the Naktong, North to the Yalu (1961), R.E. Appleman reports the
ROK forces' low combat readiness as of 25 June 1950. The ROK Army had 98,000 soldiers (65,000 combat, 33,000 support), no tanks (they had been requested from
the U.S. military, but requests were denied), and a 22-piece air force comprising 12 liaison-type and 10 AT6 advanced-trainer airplanes. There were no large
foreign military garrisons in Korea at the time of the invasion, but there were large U.S. garrisons and air forces in Japan.
</item 1>

<item 2>
Slavs
The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003),
later Serbia and Montenegro (2003–2006).
</item 2>

<item 3>
Battle of Gnila Lipa
The Battle of Gnila Lipa took place early in the World War I on 29–30 August 1914, when the Imperial Russian Army invaded Galicia and engaged the defending
Austro-Hungarian Army. It was part of a larger series of battles known collectively as the Battle of Galicia. The battle ended in a defeat of the
Austro-Hungarian forces.
</item 3>

<item 4>
Operation Storm
The HV was supported by the Croatian special police advancing from the Velebit Mountain, and the ARBiH located in the Bihać pocket, in the Army of the Republic
of Serb Krajina's (ARSK) rear. The battle, launched to restore Croatian control of of territory, representing 18.4% of the territory it claimed, and Bosnian
control of Western Bosnia, was the largest European land battle since the Second World War. Operation Storm commenced at dawn on 4 August 1995 and was declared
complete on the evening of 7 August, despite significant mopping-up operations against pockets of resistance lasting until 14 August.
</item 4>

<item 5>
History of Latvia
Seven months later, the Soviet foreign minister Vyacheslav Molotov accused the Baltic states of conspiracy against the Soviet Union. On June 16, 1940,
threatening an invasion, Soviet Union issued an ultimatum demanding that the government be replaced and that an unlimited number of Soviet troops be admitted.
Knowing that the Red Army had entered Lithuania a day before, that its troops were massed along the eastern border and mindful of the Soviet military bases in
Western Latvia, the government acceded to the demands, and Soviet troops occupied the country on June 17. Staged elections were held July 14 -- 15, 1940, whose
results were announced in Moscow 12 hours before the polls closed; Soviet documents show the election results were forged. The newly elected ``People's Assembly
''declared Latvia a Socialist Soviet Republic and applied for admission into the Soviet Union on July 21. Latvia was incorporated into the Soviet Union on
August 5, 1940. Latvian diplomatic service continued to function in exile while the republic was under the Soviet control.
</item 5>

<item 6>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 6>

<item 7>
Soviet Union in World War II
Germany invaded Poland on 1 September 1939. Joseph Stalin waited until 17 September before launching his own invasion of Poland. Part of southeastern (Karelia)
and the Salla region of Finland were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania,
and parts of Romania (Bessarabia, Northern Bukovina and the Hertza region). It was only in 1989 that the Soviet Union admitted the existence of the secret
protocol of the Nazi - Soviet pact regarding the planned divisions of these territories. The invasion of Bukovina violated the Molotov - Ribbentrop Pact, as it
went beyond the Soviet sphere agreed with the Axis.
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
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 10>
=== END ITEM id=f583c1727adcaf23 ===

=== ITEM id=0a9132845e68ba48 ===
Gold sentences and facts:
Sentence 0: The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
  Fact 0.0: The post of Governor of Vatican City was held by Marchese Camillo Serafini from the foundation of the state in 1929 until his death in 1952.
  Fact 0.1: No successor was appointed to the post of Governor of Vatican City.
  Fact 0.2: The post of Governor of Vatican City was not mentioned in the Fundamental Law of Vatican City State.
  Fact 0.3: The Fundamental Law of Vatican City State was issued by Pope John Paul II on 26 November 2000.
  Fact 0.4: The Fundamental Law of Vatican City State entered into force on 22 February 2001.
Sentence 1: Peter looks angry and is holding a knife pointed away from Christ, perhaps foreshadowing his violent reaction in Gethsemane during Jesus' arrest.
  Fact 1.0: Peter looks angry in the painting.
  Fact 1.1: Peter is holding a knife pointed away from Christ.
  Fact 1.2: The knife perhaps foreshadows Peter's violent reaction in Gethsemane during Jesus' arrest.
Sentence 2: The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
  Fact 2.0: The Papal Basilica of St. Peter in the Vatican is also called St. Peter's Basilica.
  Fact 2.1: St. Peter's Basilica is an Italian Renaissance church.
  Fact 2.2: St. Peter's Basilica is in Vatican City.
  Fact 2.3: Vatican City is the papal enclave within the city of Rome.

Retrieved items:
<item 1>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 1>

<item 2>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 2>

<item 3>
Reginald Pole
Reginald Pole (12 March 1500 -- 17 November 1558) was an English cardinal of the Roman Catholic Church and the last Roman Catholic Archbishop of Canterbury,
holding the office from 1556 to 1558, during the Counter Reformation.
</item 3>

<item 4>
Sant'Eustachio
Sant'Eustachio is a Roman Catholic titular church and minor basilica in Rome, named for the martyr Saint Eustace. It is located on Via di Sant'Eustachio in the
rione Sant'Eustachio, a block west of the Pantheon and via della Rotonda, and a block east of Sant'Ivo alla Sapienza and the Via della Dogana Vecchia.
</item 4>

<item 5>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 5>

<item 6>
The Last Supper (Leonardo)
Peter looks angry and is holding a knife pointed away from Christ, perhaps foreshadowing his violent reaction in Gethsemane during Jesus' arrest.
</item 6>

<item 7>
Statue of Pope Clement X
The Statue of Pope Clement X is one of the final sculptural works executed by the Italian artist Gian Lorenzo Bernini. It depicts Pope Clement X in the act of
benediction, and is housed in the Galleria Nazionale d'Arte Antica in the Palazzo Barberini, Rome.
</item 7>

<item 8>
Alatri Cathedral
Alatri Cathedral, otherwise the Basilica of Saint Paul (; "Basilica concattedrale di San Paolo apostolo"), is a Roman Catholic cathedral in Alatri, Lazio,
Italy, dedicated to Saint Paul. It was formerly the cathedral of the Diocese of Alatri. Since 30 September 1986 it has been a co-cathedral of the Diocese of
Anagni-Alatri. Pope Pius XII declared it a basilica minor on 10 September 1950.
</item 8>

<item 9>
Last Supper (del Castagno)
The Last Supper (1445–1450) is a fresco by the Italian Renaissance artist Andrea del Castagno, located in the refectory of the convent of Sant'Apollonia, now
the "Museo di Cenacolo di Sant'Apollonia", and accessed through a door on Via Ventisette Aprile at the corner with Santa Reparata, in Florence, region of
Tuscany. The painting depicts Jesus and the Apostles during the Last Supper, with Judas, unlike all the other apostles, sitting separately on the near side of
the table, as is common in depictions of the Last Supper in Christian art.
</item 9>

<item 10>
Dedication of Saints Peter and Paul
The Dedication of the Basilicas of the Apostles Peter and Paul is a feast day on the liturgical calendar of the Catholic Church, which is celebrated on 18
November.
</item 10>

<item 11>
Cathedral Basilica of Lima
The Basilica Cathedral of Lima, otherwise Lima Cathedral, is a Roman Catholic cathedral located in the Plaza Mayor of downtown Lima, Peru.  Construction began
in 1535, and the building has undergone many reconstructions and transformations since. It retains its colonial structure and facade. It is dedicated to St
John, Apostle and Evangelist.
</item 11>

<item 12>
St. Peter's Basilica
The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti
Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
</item 12>

<item 13>
Holy Roman Emperor
Emperor of the Holy Roman Empire Romanorum Imperator Imperial Double - headed Reichsadler used by the Habsburg emperors of the early modern period Last in
Office Francis II 5 July 1792 -- 6 August 1806 Details Style His Imperial Majesty First monarch Charlemagne Last monarch Francis II Formation 25 December 800
Abolition 6 August 1806 Appointer see Coronation of the Holy Roman Emperor
</item 13>

<item 14>
Pope Paul VI
In December 2013, Vatican officials approved a supposed miracle that was attributed to the intercession of the late pontiff which was the curing of an unborn
child in California, U.S.A in the 1990s. It was expected that Pope Francis would approve the miracle in the near future, thus, warranting the beatification of
the late pontiff. In February 2014, it was reported that the consulting Vatican theologians to the Congregation for the Causes of Saints recognized the miracle
attributed to the late pontiff.
</item 14>

<item 15>
Old St. Peter's Basilica
St. Peter's Basilica Basilica Sancti Petri 19th - century drawing of St. Peter's Basilica as it is thought to have looked around 1450. The Vatican Obelisk is on
the left, still standing on the spot where it was erected on the orders of the Emperor Caligula in 37 A.D. Basic information Geographic coordinates 41 ° 54 ′ 8
''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ / 41.90222; 12.45333 Coordinates: 41 ° 54 ′ 8 ''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ /
41.90222; 12.45333 Affiliation Roman Catholic Country Papal States Year consecrated c. 360 Ecclesiastical or organizational status Major basilica Architectural
description Architectural style Ancient Roman architecture Groundbreaking 326 - 333 (326 - 333) Completed c. 360 (c. 360)
</item 15>

<item 16>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 16>

<item 17>
Foligno Cathedral
Foligno Cathedral () is a Roman Catholic cathedral situated on the Piazza della Repubblica in the center of Foligno, Italy. The cathedral, built on the site of
an earlier basilica, is dedicated to the patron saint of the city, the martyr Felician of Foligno (San Feliciano), who was buried here in 251 AD. It is the seat
of the Bishop of Foligno.
</item 17>

<item 18>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 18>

<item 19>
Westminster Abbey
The abbey was restored to the Benedictines under the Catholic Mary I of England, but they were again ejected under Elizabeth I in 1559. In 1560, Elizabeth
re-established Westminster as a "Royal Peculiar" – a church of the Church of England responsible directly to the Sovereign, rather than to a diocesan bishop –
and made it the Collegiate Church of St Peter (that is, a non-cathedral church with an attached chapter of canons, headed by a dean.) The last of Mary's abbots
was made the first dean.
</item 19>

<item 20>
St. Peter's Basilica
Old St. Peter's Basilica was the 4th - century church begun by the Emperor Constantine the Great between 319 and 333 AD. It was of typical basilical form, a
wide nave and two aisles on each side and an apsidal end, with the addition of a transept or bema, giving the building the shape of a tau cross. It was over
103.6 metres (340 ft) long, and the entrance was preceded by a large colonnaded atrium. This church had been built over the small shrine believed to mark the
burial place of St. Peter. It contained a very large number of burials and memorials, including those of most of the popes from St. Peter to the 15th century.
Like all of the earliest churches in Rome, both this church and its successor had the entrance to the east and the apse at the west end of the building. Since
the construction of the current basilica, the name Old St. Peter's Basilica has been used for its predecessor to distinguish the two buildings.
</item 20>
=== END ITEM id=0a9132845e68ba48 ===
