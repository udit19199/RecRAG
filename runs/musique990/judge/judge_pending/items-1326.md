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

=== ITEM id=b3fdbfdf7a4c9825 ===
Gold sentences and facts:
Sentence 0: The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving secretary of the Italian Communist Party).
  Fact 0.0: The Kuybyshev Dam and Hydroelectric Station was built on the Volga River in the 1950s.
  Fact 0.1: The construction of the Kuybyshev Dam and Hydroelectric Station created the Kuybyshev Reservoir.
  Fact 0.2: The Kuybyshev Reservoir covered the existing location of the city.
  Fact 0.3: The city was completely rebuilt on a new site.
  Fact 0.4: In 1964, the city was renamed Tolyatti.
  Fact 0.5: Tolyatti was named after Palmiro Togliatti.
  Fact 0.6: Palmiro Togliatti was the longest-serving secretary of the Italian Communist Party.
Sentence 1: Ravil Velimukhamedovich Aryapov (; born February 1, 1948 in Stavropol, now Tolyatti) is a Russian professional football coach and a former player. As of July 2009, he is an assistant coach with the reserve team of FC Krylia Sovetov Samara.
  Fact 1.0: Ravil Velimukhamedovich Aryapov was born on February 1, 1948.
  Fact 1.1: Ravil Velimukhamedovich Aryapov was born in Stavropol, now Tolyatti.
  Fact 1.2: Ravil Velimukhamedovich Aryapov is a Russian professional football coach.
  Fact 1.3: Ravil Velimukhamedovich Aryapov is a former football player.
  Fact 1.4: As of July 2009, Ravil Velimukhamedovich Aryapov is an assistant coach with the reserve team of FC Krylia Sovetov Samara.

Retrieved items:
<item 1>
Milan Raspopović
Milan Raspopović received his doctoral titles in Physics and in Philosophy from University of Belgrade. His previou doctoral work was in cosmic ray physics. The
research was interrupted and then abandoned after the funding for cosmic and particle physics research, provided by the Government of Yugoslavia, came to a
halt.
</item 1>

<item 2>
Vladimir Veksler
Veksler's family moved from Zhitomir to Moscow in 1915. In 1931 he graduated from the Moscow Power Engineering Institute. He began working at the Lebedev
Physical Institute in 1936, and became involved in particle detector development and the study of cosmic rays. He participated in a number of expeditions to the
Pamir Mountains and to Mount Elbrus, which were devoted to the study of cosmic ray composition. In 1944, he began working in the field of accelerator physics,
where he became famous for the invention of the microtron, and the development of the synchrotron in independence to Edwin McMillan, pursuing the development of
modern particle accelerators.
</item 2>

<item 3>
Yakov Chubin
Yakov Chubin also known as Yakov Shub (Mstsislaw, Mogilyov Governorate, 1893 – Moscow, November 1956) served as the seventh General Secretary of the Communist
Party of the Turkmen SSR.
</item 3>

<item 4>
Oleg Petrovich Orlov
Oleg Petrovich Orlov (born April 4, 1953 in Moscow) is a biologist, participator in post-soviet human rights movements in Russia, chairman of the Board of Human
Rights Center “Memorial,” executive board member of the Center's International, Historic-Educational Society. From 2004-2006 was in the President of the Russian
Federation's council for the development of civil society and human rights institutions. Laureate of the “For Freedom of Thought” award, given in honor of
Andrei Sakharov (2009). Member of the federal political council movement “Solidarity.”
</item 4>

<item 5>
Ribal al-Assad
Ribal al-Assad was born in Damascus, the 13th of 16 siblings. He is the son of Rifaat al-Assad and his third wife Line Al-Khayer, sister in law of the late
Saudi king Abdullah bin Abdulaziz, and is thus a member of the al-Assad family. His father, Rifaat al-Assad, a younger brother of the late President Hafez
Al-Assad, was a powerful security chief and commander of the Defense Companies, who was responsible for the 1982 Hama massacre. After attempting a coup d'état,
he and his family went into exile in France, then the UK. Ribal, at the age of 9, and his family then moved to Paris, where he continued to live until the age
of 16. At the age of 16, Ribal al-Assad began High School in New York and Houston, before attending university in Boston.
</item 5>

<item 6>
Avicenna
Avicenna was born c. 980 in Afšana, a village near Bukhara (in present-day Uzbekistan), the capital of the Samanids, a Persian dynasty in Central Asia and
Greater Khorasan. His mother, named Setareh, was from Bukhara; his father, Abdullah, was a respected Ismaili scholar from Balkh, an important town of the
Samanid Empire, in what is today Balkh Province, Afghanistan, although this is not universally agreed upon. His father worked in the government of Samanid in
the village Kharmasain, a Sunni regional power. After five years, his younger brother, Mahmoud, was born. Avicenna first began to learn the Quran and literature
in such a way that when he was ten years old he had essentially learned all of them.
</item 6>

<item 7>
Alek Rapoport
Alek Rapoport (November 24, 1933, Kharkiv, Ukraine SSR – February 4, 1997, San Francisco) was a Russian Nonconformist artist, art theorist and teacher.
</item 7>

<item 8>
Moscow
Moscow is situated on the Moskva River in the Central Federal District of European Russia, making it Europe's most populated inland city. The city is well known
for its architecture, particularly its historic buildings such as Saint Basil's Cathedral with its brightly coloured domes. With over 40 percent of its
territory covered by greenery, it is one of the greenest capitals and major cities in Europe and the world, having the largest forest in an urban area within
its borders -- more than any other major city -- even before its expansion in 2012. The city has served as the capital of a progression of states, from the
medieval Grand Duchy of Moscow and the subsequent Tsardom of Russia to the Russian Empire to the Soviet Union and the contemporary Russian Federation.
</item 8>

<item 9>
Marc Aryan
Henri Markarian, better known as Marc Aryan (14 November 1926 in Valence, France – 30 November 1985 in Ohain, Belgium), was a French-Belgian singer, songwriter,
and record producer of Armenian descent born as a French citizen, who also acquired Belgian citizenship after a long residency in the country.
</item 9>

<item 10>
Vladimir Rapoport
Vladimir Abramovich Rapoport (; 6 November 1907, Vitebsk – 17 June 1975, Moscow) was a Soviet cinematographer. Vladimir Rapoport received the Stalin Prize four
times: in 1942, 1946, 1949, 1951 and the USSR State Prize in 1971.
</item 10>

<item 11>
Utva River (Perm Krai)
Utva () is a river in Perm Krai, Russia, a right tributary of the Veslyana River, which in turn is a tributary of the Kama River. The river is long, and its
drainage basin covers . The source of the river is in the extreme southwest of the Gaynsky District of Perm Krai, near the border with Kirov Oblast and the Komi
Republic. The main tributaries are the Chugrum River (right) and the Yuzhnaya Anva River (left).
</item 11>

<item 12>
Dmitry Liss
Born in 1960, Dmitry Liss is a graduate of the Moscow Conservatory, where he studied with the Music Director of the Moscow Philharmonic Orchestra, Professor
Dmitry Kitayenko. Dmitry Liss began working with this orchestra as a conductor’s assistant. Upon graduation from the conservatory in 1984 he became a conductor
of the Kuzbass Symphony Orchestra. In 1991 he was appointed to the position of Chief Conductor of this orchestra and at this time became the youngest chief
conductor in Russia. Since 1995, Dmitry Liss has served as Artistic Director/Chief Conductor of the Ural Philharmonic Orchestra. Most recently, Liss was
appointed Associate Conductor of the Russian National Orchestra (1999). In 1997-1999 he was Principal Russian Conductor of the American Russian Youth Orchestra.
</item 12>

<item 13>
Anatoly Chubais
Anatoly Borisovich Chubais (; born 16 June 1955) is a Russian politician and businessman of Russian and Jewish origin who was responsible for privatization in
Russia as an influential member of Boris Yeltsin's administration in the early 1990s. During this period, he was a key figure in introducing market economy and
the principles of private ownership to Russia after the fall of the Soviet Union.
</item 13>

<item 14>
Alexander Golitzen
Prince Alexander Golitzen (Golitsyn), (Moscow, February 28, 1908San Diego, July 26, 2005) was a Russian-born American production designer who oversaw art
direction on more than 300 movies.
</item 14>

<item 15>
Alexander Military Law Academy
Alexander Military Law Academy () (1867–1917) was an educational institution in Russian Empire that provided military law education for officers of Russian Army
and Fleet. It was established in 1867 and named after his founder, Emperor Alexander II of Russia in 1908. The Academy was situated in St. Petersburg by 96
Moika Embankment, along with many other institutions of military education.
</item 15>

<item 16>
Dmitri N. Smirnov (footballer)
Dmitri Nikolayevich Smirnov (; born 9 November 1980 in Moscow) is a Russian footballer. He is not related to Dmitry Alexandrovich Smirnov with whom he played on
the same team for several years for FC Torpedo-ZIL Moscow, Luch and Tom. To avoid confusion, he is usually referred to as Dmitri N. Smirnov.
</item 16>

<item 17>
Vadim Spiridonov
Vadim Semyonovich Spiridonov (; 14 October 1944 – 7 December 1989) was a Soviet film actor, film director. Honored Artist of the RSFSR (1984). Winner of the
State Prize of the USSR (1979), Winner of the Lenin Komsomol Prize (1980).
</item 17>

<item 18>
Victor Denisov
Victor L. Denisov (Victor Leonovich Denisov) (17 January 1944, Moscow, USSR) – a Russian playwright. The author of 33 plays. Known for depicting reality in
forms and displays that are not typical to the Russian theater. A member of the Moscow Writers Union (1995) and of the Theater Workers Union of the Russian
Federation. A specialist in American 20th century drama. A translator of more than 20 plays from English, as well as of novels, novellas, short stories and
essays. Ph.D. in philology (1982).
</item 18>

<item 19>
Yasyn Khamid
Yasyn Khamid (; born 10 January 1993 in Kharkiv, Ukraine) is a professional Ukrainian football striker of Egyptian descent who last played for Zira FK in the
Azerbaijan Premier League.
</item 19>

<item 20>
A-135 anti-ballistic missile system
The A-135 (NATO: ABM-3 Gorgon) anti-ballistic missile system is a Russian military complex deployed around Moscow to counter enemy missiles targeting the city
or its surrounding areas. It is a successor to the previous A-35, and complies with the 1972 Anti-Ballistic Missile Treaty.
</item 20>

<item 21>
Vytautas Bacevičius
Vytautas Bacevičius (born Vytautas Bacewicz in Łódź, Poland (then Russian Empire), 9 September 1905 – New York City, United States, 15 January 1970) was a
Lithuanian composer of radical and modernistic leanings. Most of his works are in an atonal idiom of his own devising. He developed a theory of 'cosmic music'
and came to regard Schoenberg's 12-note music as out-dated, regarding himself as a successor to Scriabin, André Jolivet and Varèse.
</item 21>

<item 22>
Yaroslavl
Yaroslavl () is a city and the administrative center of Yaroslavl Oblast, Russia, located northeast of Moscow. The historic part of the city, a World Heritage
Site, is located at the confluence of the Volga and the Kotorosl Rivers. It is one of the Golden Ring cities, a group of historic cities northeast of Moscow
that have played an important role in Russian history. In 2010, the city had a population of 591,486.
</item 22>

<item 23>
Neftçala
Neftçala (also known as Neftchala) is a city and the capital of the Neftchala Rayon of Azerbaijan. In the city, there is palace of culture, regional study
museum and gallery museum.
</item 23>

<item 24>
Rostov
Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake
Nero, northeast of Moscow. Population:
</item 24>

<item 25>
Oleg Lomakin
Oleg Leonidovich Lomakin (; August 29, 1924, Krasny Kholm, Tver Province, USSR – March 25, 2010, Saint Petersburg, Russian Federation) was a Russian Soviet
realist painter, Honored Artist of the RSFSR, who lived and worked in Saint Petersburg (former Leningrad). He was regarded as one of the major representatives
of the Leningrad school of painting.
</item 25>

<item 26>
Pir Syed Muhammad Binyamin Rizvi
Pir Syed Muhammad Binyamin Rizvi (Urdu: پیر سید محمد بنیامین رضوی)date of Birth 15 Aug 1959 date of Death 24 June 2004) was a Pakistani politician. He was the
oldest son of Pir Syed Mohammad Yaqoob Shah (a famous spiritual and religious scholar, and member of provincial assembly who died on 31 August 1991). On 24 June
2004 he was brutally murdered in Lahore near his House. He is buried next to his father late Pir Syed Mohammad Yaqoob Shah in his home town Phalia.
</item 26>

<item 27>
Xorazm Region
Xorazm Region (Uzbek: Xorazm viloyati, Хоразм вилояти, خارەزم ۋىلايەتى) or Khorezm Region as it is still more commonly known, is a viloyat (region) of
Uzbekistan located in the northwest of the country in the lower reaches of the Amu-Darya River. It borders with Turkmenistan, Karakalpakstan, and Bukhara
Region. It covers an area of 6,464 square kilometres (2,496 sq mi). The population is estimated to be around 1,776,700, with some 80% living in rural areas.
</item 27>

<item 28>
Ural Rakhimov
Ural Murtazovich Rakhimov (; , "Räximov Ural Mortaza ulı") (born December 13, 1961) is a Russian businessman of Bashkir ethnicity. Rakhimov is the 191st richest
man in Russia with a net worth of US$500 million as of 2011.
</item 28>

<item 29>
Yuri Chesnokov (volleyball)
Yuri Borisovich Chesnokov (; January 22, 1933 – May 30, 2010) was a Russian volleyball player who competed for the Soviet Union in the 1964 Summer Olympics. He
was born in Moscow.
</item 29>

<item 30>
Ravil Aryapov
Ravil Velimukhamedovich Aryapov (; born February 1, 1948 in Stavropol, now Tolyatti) is a Russian professional football coach and a former player. As of July
2009, he is an assistant coach with the reserve team of FC Krylia Sovetov Samara.
</item 30>

<item 31>
Mirzəhaqverdili
Mirzəhaqverdili (also, Mirzaakhverdili and Mirza-Akhverdly) is a village and municipality in the Aghjabadi Rayon of Azerbaijan. It has a population of 466.
</item 31>

<item 32>
Armenia
The TSFSR existed from 1922 to 1936, when it was divided up into three separate entities (Armenian SSR, Azerbaijan SSR, and Georgian SSR). Armenians enjoyed a
period of relative stability under Soviet rule. They received medicine, food, and other provisions from Moscow, and communist rule proved to be a soothing balm
in contrast to the turbulent final years of the Ottoman Empire. The situation was difficult for the church, which struggled under Soviet rule. After the death
of Vladimir Lenin, Joseph Stalin took the reins of power and began an era of renewed fear and terror for Armenians.
</item 32>

<item 33>
Vasik Rajlich
Vasik Rajlich (born 1971 in Cleveland, Ohio) is an International Master in chess and the author of Rybka, previously one of the strongest chess playing programs
in the world. Rajlich is a dual Czechoslovakian-American citizen by birth; he was born in the United States of America to Czech parents, at that time graduate
students, but grew up in Prague. He later spent years in the United States as a student, graduating from MIT.
</item 33>

<item 34>
Ulyanovsk Oblast
Ulyanovsk Oblast (Russian: Улья́новская о́бласть, Ulyanovskaya oblast) is a federal subject of Russia (an oblast). It is located in the Volga Federal District.
Its administrative center is the city of Ulyanovsk. Population: 1,292,799 (2010 Census).
</item 34>

<item 35>
Edward G. Robinson
After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States. Robinson arrived in New York City on
February 21, 1904. "At Ellis Island I was born again", he wrote. "Life for me began when I was 10 years old." He grew up on the Lower East Side, had his Bar
Mitzvah at First Roumanian-American Congregation, and attended Townsend Harris High School and then the City College of New York, planning to become a criminal
attorney. An interest in acting and performing in front of people led to him winning an American Academy of Dramatic Arts scholarship, after which he changed
his name to "Edward G. Robinson" (the G. standing for his original surname).
</item 35>

<item 36>
Caucasus Governorate
Caucasus Governorate (, "Kavkazskaya guberniya") was an administrative division (a "guberniya") of the Russian Empire, which existed from 1802 until 1822. Its
seat was located in Georgiyevsk. The governorate was located in the south of the European part of the Russian Empire. In 1822, the governorate was abolished and
transformed into Caucasus Oblast, with the administrative center in Stavropol.
</item 36>

<item 37>
Bolshaya Lyampa
Bolshaya Lyampa () is a river in Perm Krai, Russia, a right tributary of Uls River which in turn is a tributary of Vishera River. The river is long. Its source
is near the border with Sverdlovsk Oblast. It flows into the Uls River from the larger river's mouth. The Bolshaya Lyampa's main tributary is the Malaya Lyampa
River.
</item 37>

<item 38>
Mark Fradkin
Mark Grigoryevich Fradkin (Марк Григорьевич Фрадкин, May 4, 1914 in Vitebsk, Russian Empire, now Belarus – April 4, 1990 in Moscow, USSR) was a Soviet composer,
author of numerous popular songs (many of which were co-written with poet Yevgeny Dolmatovsky) and musical scores for forty films. In 1979, Mark Fradkin
received the USSR State Prize and, in 1985, he was granted the status of the People’s Artist of the USSR.
</item 38>

<item 39>
Tolyatti
The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing
location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving
secretary of the Italian Communist Party).
</item 39>

<item 40>
Qara Qarayev (Baku Metro)
Qara Qarayev is a Baku Metro station. It was opened on November 6, 1972. It was previously called Avrora and is named after Qara Qarayev.
</item 40>

<item 41>
Sarkis Diranian
Sarkis Diranian (; 1854 in Constantinople, now Istanbul, Ottoman Empire - 1938 in Paris, France ) was an Armenian orientalist painter. Originally from the
Ottoman Empire, he was established for many years in Paris.
</item 41>

<item 42>
Richard Ravitch
Richard Ravitch (born July 7, 1933) is an American politician and businessman who served as Lieutenant Governor of New York from 2009 to 2010. He was appointed
to the position in July 2009 by New York Governor David Paterson. A native of New York City, he earned a law degree from Yale Law School and has worked in his
family's real estate development business, a number of government and government-appointed positions, including with the New York State Urban Development
Corporation and Metropolitan Transportation Authority, and in private industry, including tenures as chairman of the Bowery Savings Bank and as the chief owner
representative in labor negotiations for Major League Baseball.
</item 42>

<item 43>
Slavs
Pomors are distinguished by the presence of Y Haplogroup N among them. Postulated to originate from southeast Asia, it is found at high rates in Uralic peoples.
Its presence in Pomors (called "Northern Russians" in the report) attests to the non-Slavic tribes (mixing with Finnic tribes of northern Eurasia). Autosomally,
Russians are generally similar to populations in central-eastern Europe but some northern Russians are intermediate to Finno-Ugric groups.
</item 43>

<item 44>
Visherka River
Visherka River () is a river in Perm Krai, Russia, a right tributary of the Kolva River. It is long, and its drainage basin covers . It flows out of lake
Chusovskoe in the north of the Cherdynsky District near its border with the Komi Republic. Its mouth is upstream of the uninhabited village of Bogatyryovo, from
the mouth of the Kolva River. Its most significant tributaries are:
</item 44>

<item 45>
Elza Ibrahimova
She also composed romances, Sonatas and Quartets. The composer's works "Ey vətən" (sung by Rashid Behbudov) described Azerbaijan all over the world. She wrote
music to the hundreds of poems of Azerbaijan poets and tens of poetic examples in Russian.
</item 45>

<item 46>
David Chavchavadze
Prince David Chavchavadze (May 20, 1924 – October 5, 2014) was an American author and a former Central Intelligence Agency (CIA) officer of Georgian-Russian
origin.
</item 46>

<item 47>
John the Hairy
Blessed John the Hairy (, also known as John the Merciful of Rostov) was a holy fool (Yurodivy), of the Russian Orthodox Church in the second half of the 16th
century. He endured a great many trials in his lifetime. "He did not have a permanent shelter, and at times took his rest at the house of his spiritual Father,
a priest at the church of the All-Holy, or with one of the aged widows."
</item 47>

<item 48>
Chelyabinsk
Chelyabinsk () is a city and the administrative center of Chelyabinsk Oblast, Russia, located in the northeast of the oblast, south of Yekaterinburg, just to
the east of the Ural Mountains, on the Miass River, on the border of Europe and Asia. Population:
</item 48>

<item 49>
Raymond Carver
Carver was born in Clatskanie, Oregon, a mill town on the Columbia River, and grew up in Yakima, Washington, the son of Ella Beatrice (née Casey) and Clevie
Raymond Carver. His father, a sawmill worker from Arkansas, was a fisherman and heavy drinker. Carver's mother worked on and off as a waitress and a retail
clerk. His brother, James Franklin Carver, was born in 1943.
</item 49>

<item 50>
Dmitry Borisovich
Dmitry Borisovich (; 11 September 1253, Rostov – 1294, Rostov) was a Russian nobleman. He was the eldest of the three sons of Prince Rostov Boris Vasylkovych
from his marriage to Princess Maria Yaroslavna of Murom. He was Prince of Rostov (1278–1286 and 1288–1294) and Prince of Uglich (1285–1288).
</item 50>
=== END ITEM id=b3fdbfdf7a4c9825 ===

=== ITEM id=86a4dd17ebb21755 ===
Gold sentences and facts:
Sentence 0: In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors. In the following season, under coach Luis, Barcelona won the Copa del Rey, beating Real Madrid. However, Maradona's time with Barcelona was short-lived and he soon left for Napoli. At the start of the 1984–85 season, Terry Venables was hired as manager and he won La Liga with noteworthy displays by German midfielder Bernd Schuster. The next season, he took the team to their second European Cup final, only to lose on penalties to Steaua Bucureşti during a dramatic evening in Seville.
  Fact 0.0: In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors
  Fact 0.1: In the following season, under coach Luis, Barcelona won the Copa del Rey
  Fact 0.2: In the following season, Barcelona beat Real Madrid in the Copa del Rey
  Fact 0.3: Maradona's time with Barcelona was short-lived
  Fact 0.4: Maradona soon left Barcelona for Napoli
  Fact 0.5: At the start of the 1984–85 season, Terry Venables was hired as Barcelona's manager
  Fact 0.6: Under Venables, Barcelona won La Liga
  Fact 0.7: German midfielder Bernd Schuster had noteworthy displays in Barcelona's La Liga win
  Fact 0.8: The next season, Barcelona took the team to their second European Cup final
  Fact 0.9: Barcelona lost that European Cup final on penalties to Steaua Bucureşti
  Fact 0.10: The European Cup final was held during a dramatic evening in Seville
Sentence 1: The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they believe to be the best player of all time.
  Fact 1.0: The Iglesia Maradoniana (literally 'Maradonian Church') is a religion
  Fact 1.1: The Iglesia Maradoniana was created by fans of the retired Argentine football player Diego Maradona
  Fact 1.2: Its creators believe Diego Maradona to be the best player of all time

Retrieved items:
<item 1>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 1>

<item 2>
FC Barcelona
In the 2005–06 season, Barcelona repeated their league and Supercup successes. The pinnacle of the league season arrived at the Santiago Bernabéu Stadium in a
3–0 win over Real Madrid. It was Frank Rijkaard's second victory at the Bernabéu, making him the first Barcelona manager to win there twice. Ronaldinho's
performance was so impressive that after his second goal, which was Barcelona's third, some Real Madrid fans gave him a standing ovation. In the Champions
League, Barcelona beat the English club Arsenal in the final. Trailing 1–0 to a 10-man Arsenal and with less than 15 minutes remaining, they came back to win
2–1, with substitute Henrik Larsson, in his final appearance for the club, setting up goals for Samuel Eto'o and fellow substitute Juliano Belletti, for the
club's first European Cup victory in 14 years.
</item 2>

<item 3>
FC Barcelona
In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors. In the following season, under coach Luis, Barcelona won the
Copa del Rey, beating Real Madrid. However, Maradona's time with Barcelona was short-lived and he soon left for Napoli. At the start of the 1984–85 season,
Terry Venables was hired as manager and he won La Liga with noteworthy displays by German midfielder Bernd Schuster. The next season, he took the team to their
second European Cup final, only to lose on penalties to Steaua Bucureşti during a dramatic evening in Seville.
</item 3>

<item 4>
Mido (footballer)
Mido started his career with Zamalek in Egypt in 1999. He left the club for Gent of Belgium in 2000, where he won the Belgian Ebony Shoe. This led to a move to
Dutch side Ajax in 2001, from where he joined Celta Vigo on loan in 2003. His next destination was Marseille in France and he left them for Italian side Roma in
2004. He joined English side Tottenham Hotspur on an 18 - month loan in 2005 and eventually joined the club permanently in 2006. He left the club in 2007 to
join Middlesbrough, from whom he joined Wigan Athletic, Zamalek, West Ham United and Ajax on loan. In 2011, he rejoined Zamalek, before joining Barnsley in
2012. He also played for Egypt 51 times, scoring 20 goals. Mido retired from football in June 2013.
</item 4>

<item 5>
FC Barcelona
Barcelona won the treble in the 2014–2015 season, winning La Liga, Copa del Rey and UEFA Champions League titles, and became the first European team to have won
the treble twice. On 17 May, the club clinched their 23rd La Liga title after defeating Atlético Madrid. This was Barcelona's seventh La Liga title in the last
ten years. On 30 May, the club defeated Athletic Bilbao in the Copa del Rey final at Camp Nou. On 6 June, Barcelona won the UEFA Champions League final with a
3–1 win against Juventus, which completed the treble, the club's second in 6 years. Barcelona's attacking trio of Messi, Suárez and Neymar, dubbed MSN, scored
122 goals in all competitions, the most in a season for an attacking trio in Spanish football history.
</item 5>

<item 6>
El Clásico
El Clásico Team kits -- Real Madrid in white, Barcelona in blue and red Locale Spain Teams Barcelona Real Madrid Latest meeting Barcelona 5 -- 1 Real Madrid La
Liga (28 October 2018) Next meeting Real Madrid v. Barcelona La Liga (3 March 2019) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics
Meetings total Competitive matches: 238 Exhibition matches: 34 Total matches: 272 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona
(20) Total matches: Barcelona (113) Most player appearances Manolo Sanchís (43) Top scorer Lionel Messi (26) Largest victory Real Madrid 11 -- 1 Barcelona Copa
del Rey (19 June 1943)
</item 6>

<item 7>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 7>

<item 8>
David Beckham
As the summer 2003 transfer window approached, Manchester United appeared keen to sell Beckham to Barcelona and the two clubs even announced that they reached a
deal for Beckham's transfer, but instead he joined reigning Spanish champions Real Madrid for €37 million on a four-year contract. Beckham was the latest
signing in the Galácticos era of global stars signed by club president Florentino Pérez every summer. The news came as a bitter blow to the newly elected
Barcelona president Joan Laporta, who based much of his presidential campaign on signing Beckham. Though announced in mid-June, the transfer was completed on 1
July 2003, making him the third Englishman to play for the club, after Laurie Cunningham and Steve McManaman. Following a successful medical on 2 July, Beckham
was unveiled in front of 500 accredited journalists from 25 countries at Real's basketball facility, where he was handed the famous white shirt by club legend
Alfredo Di Stéfano. Although Beckham had worn the number seven shirt for Manchester United and England, he was unable to wear it at Madrid as it was assigned to
club captain Raúl.
</item 8>

<item 9>
Julio César Benítez
Julio César Benítez Amodeo (October 1, 1940 – April 6, 1968) was an Uruguayan footballer, known for his time in FC Barcelona from 1961 until his surprising
death in 1968.
</item 9>

<item 10>
FC Barcelona
Barcelona Full name Futbol Club Barcelona Nickname (s) Barça or Blaugrana (team) Culés or Barcelonistas (supporters) Blaugranes or Azulgranas (supporters) Short
name FCB Founded 29 November 1899; 117 years ago (1899 - 11 - 29) as Foot - Ball Club Barcelona Ground Camp Nou Ground Capacity 99,354 President Josep Maria
Bartomeu Coach Ernesto Valverde League La Liga 2016 -- 17 La Liga, 2nd Website Club website Home colours Away colours Third colours Current season
</item 10>

<item 11>
Marko Arnautović
Arnautović began his career in his native Austria playing in the youth teams for a number of clubs in the Vienna area before he signed a contract with Dutch
club Twente in 2006. He impressed at De Grolsch Veste and after a fine 2008–09 season he joined Italian giants Inter Milan on loan, where he made only three
appearances due to injury. He joined German side Werder Bremen in June 2010 and became a regular member of the first team. In September 2013, Arnautović joined
English side Stoke City. He spent four seasons in Stoke scoring 26 goals in 145 appearances. He joined West Ham United in July 2017 for a fee of £20 million.
</item 11>

<item 12>
UEFA Men's Player of the Year Award
Year Player Club UEFA Best Player in Europe Award 2010 -- 11 Lionel Messi Barcelona 2011 -- 12 Andrés Iniesta Barcelona 2012 -- 13 Franck Ribéry Bayern Munich
2013 -- 14 Cristiano Ronaldo Real Madrid 2014 -- 15 Lionel Messi Barcelona 2015 -- 16 Cristiano Ronaldo Real Madrid UEFA Men's Player of the Year Award 2016 --
17 Cristiano Ronaldo Real Madrid
</item 12>

<item 13>
FC Barcelona
Barcelona is one of three founding members of the Primera División that have never been relegated from the top division, along with Athletic Bilbao and Real
Madrid. In 2009, Barcelona became the first Spanish club to win the continental treble consisting of La Liga, Copa del Rey, and the UEFA Champions League, and
also became the first football club to win six out of six competitions in a single year, completing the sextuple in also winning the Spanish Super Cup, UEFA
Super Cup and FIFA Club World Cup. In 2011, the club became European champions again and won five trophies. This Barcelona team, which reached a record six
consecutive Champions League semi-finals and won 14 trophies in just four years under Pep Guardiola, is considered by some in the sport to be the greatest team
of all time. In June 2015, Barcelona became the first European club in history to achieve the continental treble twice.
</item 13>

<item 14>
Iglesia Maradoniana
The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they
believe to be the best player of all time.
</item 14>

<item 15>
Josep Domènech i Estapà
His works in Barcelona include the church of Sant Andreu del Palomar (1881, with Pere Falqués), Teatre Poliorama and Reial Acadèmia de les Ciències (1883),
Palau de la Justícia - Palace of Justice courthouse (1887-1908, with Enric Sagnier i Villavecchia), Palau Montaner, now the Delegación del Gobierno Español
(Delegation of the Spanish Government) in Barcelona (1889-1896, with Lluís Domènech i Montaner), the University of Barcelona's Faculty of Medicine (1904),
Modelo prison (1904, with Salvador Vinyals i Sabaté), the Amparo de Santa Lucía / Empar de Santa Llúcia home for the blind, which eventually became the Museu de
la Ciència de Barcelona, now known as CosmoCaixa Barcelona (1904-1909), the Fabra Observatory (1906), Catalana de Gas i electricitat building and water tower
(1908),
</item 15>

<item 16>
Christian Sánchez (Mexican footballer)
Christian Emmanuel Sánchez Narváez (born April 4, 1989 in Guadalajara, Jalisco) is a Mexican football defender who plays for Alebrijes de Oaxaca in Ascenso MX.
Sánchez was a member of the 2005 FIFA U-17 World Championship squad that won the championship. Sánchez was transferred to Monarcas Morelia on December 14, 2009
but was released after the season.
</item 16>

<item 17>
Gabriel Paletta
Born in Argentina to parents of Italian descent, Paletta represented his birth nation at the under-20 level, participating in the 2005 FIFA World Youth
Championship in the Netherlands. He started all seven matches as Argentina won the title. In 2014, Paletta was called up to the Italy national team and made his
debut in a friendly against Spain. He represented Italy at the FIFA World Cup later that year.
</item 17>

<item 18>
FC Barcelona
In 2010, Forbes evaluated Barcelona's worth to be around €752 million (USD $1 billion), ranking them fourth after Manchester United, Real Madrid, and Arsenal,
based on figures from the 2008–09 season. According to Deloitte, Barcelona had a recorded revenue of €366 million in the same period, ranking second to Real
Madrid, who generated €401 million in revenue. In 2013, Forbes magazine ranked Barcelona the third most valuable sports team in the world, behind Real Madrid
and Manchester United, with a value of $2.6 billion. In 2014, Forbes ranked them the second most valuable sports team in the world, worth $3.2 billion, and
Deloitte ranked them the world's fourth richest football club in terms of revenue, with an annual turnover of €484.6 million.
</item 18>

<item 19>
FC Barcelona
On 4 January 2016, Barcelona's transfer ban ended. The same day, they registered 77 players across all categories and ages, and both last summer signings Arda
Turan and Aleix Vidal became eligible to play with the first team. On 10 February, qualifying for the sixth Copa del Rey final in the last eight seasons, Luis
Enrique’s Barcelona broke the club's record of 28 consecutive games unbeaten in all competitions set by Guardiola’s team in the 2010–11 season, with a 1–1 draw
with Valencia in the second leg of the 2015–16 Copa del Rey.
</item 19>

<item 20>
José Quirante
He played for FC Barcelona and Real Madrid. When playing for Real, he did not give up his attachment to Barcelona. He was the first footballer to play for the
two rivals.
</item 20>
=== END ITEM id=86a4dd17ebb21755 ===

=== ITEM id=7ba387f78c1fd1d6 ===
Gold sentences and facts:
Sentence 0: Ban Hinlat is a fishing village in Mounlapamok District, Champasak Province, in southern Laos. It is located near the border with Cambodia.
  Fact 0.0: Ban Hinlat is a fishing village in Mounlapamok District, Champasak Province, in southern Laos.
  Fact 0.1: Ban Hinlat is located near the border with Cambodia.
Sentence 1: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 1.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 1.1: The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean.
  Fact 1.2: The Ottoman-Portuguese naval wars in the Indian Ocean continued throughout the 16th century.
  Fact 1.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 1.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage.
  Fact 1.5: The Ajuran Empire's new coinage followed the Ottoman pattern.
  Fact 1.6: The Ajuran Empire's coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar, also known as Burma, is the northwestern-most country of mainland Southeast Asia.
  Fact 2.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 2.3: Myanmar lies to the southeast of the Himalayas.
  Fact 2.4: The Bay of Bengal is to the west of Myanmar.
  Fact 2.5: The Andaman Sea is to the south of Myanmar.
  Fact 2.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 3.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 3.1: The dynasty defeated Siam in 1614.
  Fact 3.2: The dynasty restored a smaller, more manageable kingdom.
  Fact 3.3: The restored kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 3.4: The Restored Toungoo kings created a legal and political framework.
  Fact 3.5: The legal and political framework of the Restored Toungoo kings had basic features that would continue well into the 19th century.
  Fact 3.6: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 3.7: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 3.8: The trade and secular administrative reforms of the Toungoo dynasty built a prosperous economy for more than 80 years.
  Fact 3.9: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 3.10: From the 1720s onward, the kingdom was beset with a nagging rebellion in Lan Na.
  Fact 3.11: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 3.12: Hanthawaddy forces sacked Ava in 1752.
  Fact 3.13: The sacking of Ava in 1752 ended the 266-year-old Toungoo Dynasty.

Retrieved items:
<item 1>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 1>

<item 2>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 2>

<item 3>
Somalis
Somalis (Somali: Soomaali, Arabic: صومال‎) are an ethnic group inhabiting the Horn of Africa (Somali Peninsula). The overwhelming majority of Somalis speak the
Somali language, which is part of the Cushitic branch of the Afro-Asiatic family. They are predominantly Sunni Muslim. Ethnic Somalis number around 16-20
million and are principally concentrated in Somalia (around 12.3 million), Ethiopia (4.6 million), Kenya (2.4 million), and Djibouti (464,600), with many also
residing in parts of the Middle East, North America and Europe.
</item 3>

<item 4>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 4>

<item 5>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 5>

<item 6>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 6>

<item 7>
Djibouti
Djibouti ( (listen) jih-BOO-tee; Afar: Yibuuti, Arabic: جيبوتي‎ Jībūtī, French: Djibouti, Somali: Jabuuti, officially the Republic of Djibouti) is a country
located in the Horn of Africa. It is bordered by Eritrea in the north, Ethiopia in the west and south, and Somalia in the southeast. The remainder of the border
is formed by the Red Sea and the Gulf of Aden at the east. Djibouti occupies a total area of 23,200 km2 (8,958 sq mi). The state of Djibouti is predominantly
inhabited by two ethnic groups, the Somali and the Afar people, the Somalis being the major ethnic group of the country.
</item 7>

<item 8>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 8>

<item 9>
Somalis
In 1975, the most prominent government reforms regarding family law in a Muslim country were set in motion in the Somali Democratic Republic, which put women
and men, including husbands and wives, on complete equal footing. The 1975 Somali Family Law gave men and women equal division of property between the husband
and wife upon divorce and the exclusive right to control by each spouse over his or her personal property.
</item 9>

<item 10>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 10>
=== END ITEM id=7ba387f78c1fd1d6 ===

=== ITEM id=575bd68b7d04cf74 ===
Gold sentences and facts:
Sentence 0: Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of their time in political debates,advertisements and political parties programs.
  Fact 0.0: Media in Pristina followed all elections held in Kosova.
  Fact 0.1: Media in Pristina had a great impact on the Kosova local elections of 2013.
  Fact 0.2: In the Kosova local elections of 2013, media dedicated most of their time to political debates, advertisements, and political parties' programs.
Sentence 1: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 1.0: Serbian, pronounced [sr̩̂pskiː], is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 1.1: Serbian is the official language of Serbia.
  Fact 1.2: Serbian is co-official in the territory of Kosovo.
  Fact 1.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 1.4: Serbian is a recognized minority language in Montenegro.
  Fact 1.5: Serbian is spoken by the relative majority of the population in Montenegro.
  Fact 1.6: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
Sentence 2: Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 – the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a massive celebration.
  Fact 2.0: Every year a 'Brotherhood and Unity' relay race is organized in Montenegro, Macedonia, and Serbia.
  Fact 2.1: The Brotherhood and Unity relay race ends at the House of Flowers in Belgrade on May 25.
  Fact 2.2: The House of Flowers in Belgrade is the final resting place of Tito.
  Fact 2.3: At the same time, runners in Slovenia, Croatia, and Bosnia and Herzegovina set off for Kumrovec.
  Fact 2.4: Kumrovec is Tito's birthplace in northern Croatia.
  Fact 2.5: The relay is a left-over from Yugoslav times.
  Fact 2.6: In Yugoslav times, young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a massive celebration.
Sentence 3: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia. The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
  Fact 3.0: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film.
  Fact 3.1: The film Belgrade was directed by Boris Malagurski.
  Fact 3.2: The film Belgrade is about Belgrade, the capital of Serbia.
  Fact 3.3: The documentary film Belgrade had its world premiere on 19 October 2013 at Sava Centar in Belgrade.
  Fact 3.4: The documentary film Belgrade was aired on Radio Television Serbia on 20 October 2014.

Retrieved items:
<item 1>
Communications in Somalia
The Mogadishu-based Somali National Television is the principal national public service broadcaster. On March 18, 2011, the Ministry of Information of the
Transitional Federal Government began experimental broadcasts of the new TV channel. After a 20-year hiatus, the station was shortly thereafter officially
re-launched on April 4, 2011. SNTV broadcasts 24 hours a day, and can be viewed both within Somalia and abroad via terrestrial and satellite platforms.
</item 1>

<item 2>
Languages of Italy
There are approximately 34 living spoken languages and related dialects in Italy, most of which are indigenous evolutions of Vulgar Latin, and thus are
classified as Romance languages. Although they are sometimes referred to as regional languages, there is no uniformity within any Italian region, and speakers
from one locale within a region are typically very aware of features that distinguish their local language from the speech of other places nearby. The official
and most widely spoken language is Italian, a descendant of Tuscan.
</item 2>

<item 3>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 3>

<item 4>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 4>

<item 5>
List of territorial entities where English is an official language
The following is a list of territories where English is an official language, that is, a language used in citizen interactions with government officials. In
2015, there were 54 sovereign states and 27 non-sovereign entities where English was an official language. Many country subdivisions have declared English an
official language at the local or regional level.
</item 5>

<item 6>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 6>

<item 7>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 7>

<item 8>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 8>

<item 9>
Miami
Miami is a major television production center, and the most important city in the U.S. for Spanish language media. Univisión, Telemundo and UniMÁS have their
headquarters in Miami, along with their production studios. The Telemundo Television Studios produces much of the original programming for Telemundo, such as
their telenovelas and talk shows. In 2011, 85% of Telemundo's original programming was filmed in Miami. Miami is also a major music recording center, with the
Sony Music Latin and Universal Music Latin Entertainment headquarters in the city, along with many other smaller record labels. The city also attracts many
artists for music video and film shootings.
</item 9>

<item 10>
Josip Broz Tito
Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 –
the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern
Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a
massive celebration.
</item 10>
=== END ITEM id=575bd68b7d04cf74 ===

=== ITEM id=344659eb23c458e6 ===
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
  Fact 1.4: WWNQ's country music format is branded as 94.3 The Dude.
Sentence 2: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 2.0: Charleston lost the status of state capital to Columbia in 1786.
  Fact 2.1: Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 2.2: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 2.3: The cotton gin made short-staple cotton profitable.
  Fact 2.4: Short-staple cotton was more easily grown in the upland areas.
  Fact 2.5: Cotton quickly became South Carolina's major export commodity.
  Fact 2.6: The Piedmont region was developed into cotton plantations.
  Fact 2.7: The sea islands and Lowcountry were already devoted to cotton plantations.
  Fact 2.8: Slaves were the primary labor force within Charleston.
  Fact 2.9: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.
Sentence 3: The Peace Center is a performing arts center located in Greenville, South Carolina. It is composed of a concert hall, theater, and amphitheatre. It is located adjacent to Falls Park. It hosts over 300 events each year, including classical music, Broadway shows, and appearances by popular artists such as David Copperfield.
  Fact 3.0: The Peace Center is a performing arts center located in Greenville, South Carolina.
  Fact 3.1: The Peace Center is composed of a concert hall, theater, and amphitheatre.
  Fact 3.2: The Peace Center is located adjacent to Falls Park.
  Fact 3.3: The Peace Center hosts over 300 events each year.
  Fact 3.4: The Peace Center hosts classical music events.
  Fact 3.5: The Peace Center hosts Broadway shows.
  Fact 3.6: The Peace Center hosts appearances by popular artists such as David Copperfield.

Retrieved items:
<item 1>
KQSC
KQSC (1530 AM) is a radio station licensed to broadcast from Colorado Springs, Colorado, United States, with a daytime power of 15,000 watts, and can be heard
by day from the outskirts of Denver to the state's border with New Mexico.
</item 1>

<item 2>
Peace Center
The Peace Center is a performing arts center located in Greenville, South Carolina. It is composed of a concert hall, theater, and amphitheatre. It is located
adjacent to Falls Park. It hosts over 300 events each year, including classical music, Broadway shows, and appearances by popular artists such as David
Copperfield.
</item 2>

<item 3>
KPSD-FM
KPSD-FM (97.1 FM) is a radio station licensed to Eagle Butte, South Dakota. The station is owned by the South Dakota Bureau of Information and
Telecommunication, and is an affiliate of South Dakota Public Broadcasting's radio network.
</item 3>

<item 4>
WPFM
WPFM "K-Love" is a commercial radio station located in Panama City, Florida, licensed to broadcast on 107.9 FM. WPFM is owned and operated by Educational Media
Foundation and formerly aired a Rhythmic Top 40 music format branded as "Hot 107.9".
</item 4>

<item 5>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 5>

<item 6>
KRSU (FM)
KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music
Network", originating from KSJN in Minneapolis/St. Paul.
</item 6>

<item 7>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 7>

<item 8>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 8>

<item 9>
KAPE
KAPE (1550 AM, "Cape Radio 1550") is an American radio station licensed to serve the community of Cape Girardeau, Missouri. The station is owned by Withers
Broadcasting and the broadcast license is held by Withers Broadcasting Company of Missouri, LLC.
</item 9>

<item 10>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 10>
=== END ITEM id=344659eb23c458e6 ===

=== ITEM id=a2911726b9b2bcaa ===
Gold sentences and facts:
Sentence 0: William A. Gahl is the current Clinical Director of the National Human Genome Research Institute at the NIH main campus in Bethesda, MD.
  Fact 0.0: William A. Gahl is the current Clinical Director of the National Human Genome Research Institute.
  Fact 0.1: The National Human Genome Research Institute is at the NIH main campus in Bethesda, MD.
Sentence 1: The Office of Science Education (OSE) of the United States National Institutes of Health plans, develops, and coordinates a comprehensive science education program to strengthen and enhance efforts of the NIH to attract young people to biomedical and behavioral science careers and to improve science literacy in both adults and children.
  Fact 1.0: The Office of Science Education (OSE) is part of the United States National Institutes of Health.
  Fact 1.1: The OSE plans a comprehensive science education program.
  Fact 1.2: The OSE develops a comprehensive science education program.
  Fact 1.3: The OSE coordinates a comprehensive science education program.
  Fact 1.4: The science education program strengthens and enhances efforts of the NIH to attract young people to biomedical and behavioral science careers.
  Fact 1.5: The science education program aims to improve science literacy in both adults and children.

Retrieved items:
<item 1>
Office of Science Education
The Office of Science Education (OSE) of the United States National Institutes of Health plans, develops, and coordinates a comprehensive science education
program to strengthen and enhance efforts of the NIH to attract young people to biomedical and behavioral science careers and to improve science literacy in
both adults and children.
</item 1>

<item 2>
United States Society for Education through Art
The United States Society for Education through Art (USSEA) is an American national association whose members work in curriculum development, teaching and
research related to art education and cultural differences, and who share interests in art educational content and strategies which promote tolerance and
appreciation of the arts of non-mainstream cultural peoples. The mission of the society is to promote greater understanding and respect for learners from all
ethnic, minority, and socio-cultural backgrounds through research, art curricula, instruction, and practices that are inclusive and culturally sensitive.
</item 2>

<item 3>
Cuyamaca Outdoor School
Opened in 1946, Cuyamaca Outdoor School, the first Outdoor School in California and the only Outdoor School in San Diego County that is certified by ROSS
(Residential Outdoor Science Schools) and COSA (California Outdoor Schools Administration), is owned by San Diego County Office of Education and located in the
Cuyamaca Rancho State Park and Cleveland National Forest in Descanso, California. During the school year students, generally 6th graders, come to learn subjects
related to outdoor education, staying between four and five days. On campus there are several dormitory facilities, a dining hall, multipurpose room, activity
building and infirmary. The construction of several new buildings on campus has been "certified gold" by the U.S. Green Building Council.
</item 3>

<item 4>
United States Department of Homeland Security
United States Department of Homeland Security Seal of the U.S. Department of Homeland Security Flag of the U.S. Department of Homeland Security Nebraska Avenue
Complex, DHS headquarters Agency overview Formed November 25, 2002; 15 years ago (2002 - 11 - 25) Jurisdiction United States Headquarters Nebraska Avenue
Complex, Washington, D.C., U.S. 38 ° 56 ′ 17 ''N 77 ° 4 ′ 56'' W ﻿ / ﻿ 38.93806 ° N 77.08222 ° W ﻿ / 38.93806; - 77.08222 Employees 229,000 (2017) Annual budget
$40.6 billion (2017) Agency executives Kirstjen Nielsen, Secretary Elaine Duke, Deputy Secretary Child agencies United States Citizenship and Immigration
Services U.S. Customs and Border Protection Federal Emergency Management Agency U.S.
</item 4>

<item 5>
United States Department of Homeland Security
Customs and Border Protection Federal Emergency Management Agency U.S. Immigration and Customs Enforcement Transportation Security Administration United States
Coast Guard National Protection and Programs Directorate United States Secret Service Federal Law Enforcement Training Center Citizenship & Immigration Services
Ombudsmen Domestic Nuclear Detection Office Management Directorate Office for Civil Rights & Civil Liberties Office of General Counsel Office of Health Affairs
Office of Intelligence & Analysis Office of Legislative Affairs Office of Operations Coordination Office of Partnership & Engagement Office of Policy Office of
Public Affairs Office of the Inspector General Privacy Office Science & Technology Directorate Website www.dhs.gov ``The DHS March ''
</item 5>

<item 6>
Office of National Drug Control Policy
Office of National Drug Control Policy Agency overview Formed October 27, 1986; 30 years ago (1986 - 10 - 27) Headquarters Washington, D.C., U.S. Annual budget
$31.4 billion Agency executive Richard Baum (Acting), Director Parent agency Executive Office of the President Website
usa.gov/federal-agencies/office-of-national-drug-control-policy
</item 6>

<item 7>
United States Department of Health and Human Services
The Department of Health, Education, and Welfare was renamed the Department of Health and Human Services (HHS) in 1979, when its education functions were
transferred to the newly created United States Department of Education under the Department of Education Organization Act. HHS was left in charge of the Social
Security Administration, agencies constituting the Public Health Service, and Family Support Administration.
</item 7>

<item 8>
Ministry of Education, Science and Technology (Nepal)
The Ministry of Education, Science and Technology (Nepali: शिक्षा, विज्ञान तथा प्रविधि मन्त्रालय) is a governmental body of Nepal responsible for the overall
development of education in Nepal. The ministry is responsible for formulating educational policies and plans and managing and implementing them across the
country through the institutions under it. In 2018, under the second Oli cabinet, the portfolio of the ministry was enlarged and the portfolios of Science and
Technology were added to the then Ministry of Education, while the Ministry of Science and Technology was discontinued. The current minister of Education,
Science and Technology is Giriraj Mani Pokharel, who has already had this post in the first Oli cabinet in 2015.
</item 8>

<item 9>
Internet Society
The Internet Society (ISOC) is an American nonprofit organization founded in 1992 to provide leadership in Internet-related standards, education, access, and
policy. Its mission is "to promote the open development, evolution and use of the Internet for the benefit of all people throughout the world".
</item 9>

<item 10>
Schmidt Ocean Institute
The Schmidt Ocean Institute is a non-profit private foundation focused on oceanography, founded in March 2009 by Eric Schmidt and Wendy Schmidt. The Institute’s
goal is to advance ocean exploration, discovery, and knowledge using technological advances, data-rich observation and analysis, and open sharing of
information.
</item 10>

<item 11>
Franklin Institute
The Franklin Institute is a science museum and the center of science education and research in Philadelphia, Pennsylvania. It is named after the American
scientist and statesman, Benjamin Franklin, and houses the Benjamin Franklin National Memorial. Founded in 1824, the Franklin Institute is one of the oldest
centers of science education and development in the United States.
</item 11>

<item 12>
HOSA (organization)
HOSA - Future Health Professionals, formerly known as Health Occupations Students of America (HOSA), is a national career and technical student organization
endorsed by the U.S. Department of Education and the Health Science Technology Education Division of ACTE. HOSA is composed of middle school, secondary, and
post secondary / collegiate students, along with professional, alumni, and honorary members. It is headquartered in Southlake, Texas, and is the largest student
organization which prepares students to enter the healthcare field.
</item 12>

<item 13>
Emergency Management Institute
The Emergency Management Institute (EMI) of the United States Federal Emergency Management Agency serves as the national focal point for the development and
delivery of emergency management training to enhance the capabilities of state, territorial, local, and tribal government officials; volunteer organizations;
FEMA's disaster workforce; other Federal agencies; and the public and private sectors to minimize the impact of disasters and emergencies on the American
public. EMI curricula are structured to meet the needs of this diverse audience with an emphasis on separate organizations working together in all-hazards
emergencies to save lives and protect property. Particular emphasis is placed on governing doctrine such as the National Response Framework (NRF), National
Incident Management System (NIMS), and the National Preparedness Guidelines. EMI is fully accredited by the International Association for Continuing Education
and Training (IACET) and the American Council on Education (ACE). The instruction is based upon the principles of Emergency Management and instructional systems
design, which create a framework within whole communities to reduce vulnerability to hazards and to cope with disasters.
</item 13>

<item 14>
Kansas Academy of Mathematics and Science
The Kansas Academy of Mathematics and Science (KAMS) is a two-year, residential, early-entrance-to-college program for U.S. high school juniors and seniors who
are academically talented in the areas of mathematics and science. Located on the Fort Hays State University campus in Hays, Kansas, students concurrently
complete their last two years of high school while earning over 60 college credits.
</item 14>

<item 15>
United States Olympic Training Center
The Colorado Springs OTC was the first to be built, and has been the home of the U.S. Olympic Committee since 1978. Its location on the former Ent Air Force
Base was selected for its relatively high elevation, which is often thought to improve training effectiveness. Its facilities include an Olympic - size swimming
pool, an indoor shooting range, the Olympic Training Center Velodrome, two sports centers housing numerous gymnasiums and weight rooms, and a sports science
laboratory, in addition to an athlete center and dining hall, several dormitories, a visitors' center, and the offices of both the USOC and U.S. Paralympics.
</item 15>

<item 16>
University of Notre Dame
It also operates facilities in Chicago and Cincinnati for its executive MBA program. Additionally, the Alliance for Catholic Education program offers a Master
of Education program where students study at the university during the summer and teach in Catholic elementary schools, middle schools, and high schools across
the Southern United States for two school years.
</item 16>

<item 17>
Technical Education Center Osceola
The Technical Education Center Osceola (TECO) is an institution in unincorporated Osceola County, Florida, United States designed to train individuals for
entry-level employment and to improve current job skills for employed students. In August 1999 the "Professional And Technical High School (PATHS)" opened on
TECO’s Central Florida campus. PATHS allows high school students from all over the Osceola County School District to take advantage of TECO’s technical
programs.
</item 17>

<item 18>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 18>

<item 19>
Okinawa Institute of Science and Technology
The is an interdisciplinary graduate school located in Onna, Okinawa Prefecture, Japan. The school offers a 5-year PhD program in Science. Over half of the
faculty and students are recruited from outside Japan, and all education and research is conducted entirely in English.
</item 19>

<item 20>
Office of Innovation and Improvement
The Office of Innovation and Improvement (OII) is responsible for managing innovation grants and policy for the United States Department of Education.
</item 20>
=== END ITEM id=a2911726b9b2bcaa ===
