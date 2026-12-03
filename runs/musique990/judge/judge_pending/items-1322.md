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

This file has 9 items.

=== ITEM id=9e1015b3334baac5 ===
Gold sentences and facts:
Sentence 0: Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions, defeating Eric Butorac and Jean-Julien Rojer in the final.
  Fact 0.0: Andy Murray and Jamie Murray were the defending champions.
  Fact 0.1: Andy Murray and Jamie Murray decided to participate at Basel instead of defending their title there.
  Fact 0.2: Bob Bryan and Mike Bryan became the new champions.
  Fact 0.3: Bob Bryan and Mike Bryan defeated Eric Butorac and Jean-Julien Rojer in the final.
Sentence 1: Novak Djokovic was the two - time defending champion in the Gentlemen's Singles, but he lost in the third round to Sam Querrey, ending a 30 - match winning streak in Grand Slams and Djokovic's hopes of becoming the first man to achieve the golden calendar slam. The Gentlemen's Singles title was won by Andy Murray. Serena Williams successfully defended her Ladies' Singles title and equaled Steffi Graf's Open Era record of 22 major singles titles.
  Fact 1.0: Novak Djokovic was the two-time defending champion in the Gentlemen's Singles.
  Fact 1.1: Novak Djokovic lost in the third round to Sam Querrey.
  Fact 1.2: Djokovic's loss to Sam Querrey ended a 30-match winning streak in Grand Slams.
  Fact 1.3: Djokovic's loss to Sam Querrey ended his hopes of becoming the first man to achieve the golden calendar slam.
  Fact 1.4: The Gentlemen's Singles title was won by Andy Murray.
  Fact 1.5: Serena Williams successfully defended her Ladies' Singles title.
  Fact 1.6: Serena Williams equaled Steffi Graf's Open Era record of 22 major singles titles.

Retrieved items:
<item 1>
2018 Australian Open – Men's Singles
Men's Singles 2018 Australian Open Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2, 6 -- 7, 6 -- 3, 3 -- 6, 6 -- 1 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2017 Australian Open 2019 →
</item 1>

<item 2>
2011 Valencia Open 500 – Doubles
Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions,
defeating Eric Butorac and Jean-Julien Rojer in the final.
</item 2>

<item 3>
2017 Australian Open – Men's Singles
Men's Singles 2017 Australian Open Champion Roger Federer Runner - up Rafael Nadal Final score 6 -- 4, 3 -- 6, 6 -- 1, 3 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2016 Australian Open 2018 →
</item 3>

<item 4>
2018 Wimbledon Championships
000,000 Surface Grass Location Church Road SW19, Wimbledon, London, United Kingdom Venue All England Lawn Tennis and Croquet Club Champions Men's Singles Novak
Djokovic Women's Singles Angelique Kerber Men's Doubles Mike Bryan / Jack Sock Women's Doubles Barbora Krejčíková / Kateřina Siniaková Mixed Doubles Alexander
Peya / Nicole Melichar Boys' Singles Tseng Chun - hsin Girls' Singles Iga Świątek Boys' Doubles Yankı Erel / Otto Virtanen Girls' Doubles Wang Xinyu / Wang Xiyu
Gentlemen's Invitation Doubles Tommy Haas / Mark Philippoussis Ladies' Invitation Doubles Kim Clijsters / Rennae Stubbs Senior Gentlemen's Invitation Doubles
Jonas Björkman / Todd Woodbridge Wheelchair Men's Singles Stefan Olsson Wheelchair Women's Singles Diede de Groot Wheelchair Men's Doubles Alfie Hewett / Gordon
Reid Wheelchair Women's Doubles Diede de Groot / Yui Kamiji Wheelchair Quad Doubles Andrew Lapthorne / David Wagner ← 2017 Wimbledon Championships 2019 →
</item 4>

<item 5>
2017 Wimbledon Championships – Men's Singles
Men's Singles 2017 Wimbledon Championships Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 3, 6 -- 1, 6 -- 4 Details Draw 128 (16 Q / 8 WC)
Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women seniors WC Doubles men women ← 2016 Wimbledon Championships
2018 →
</item 5>

<item 6>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him/her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top-ranked amateur players; professional players were prohibited from participating. This changed with the advent of the open era in
1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia Wade
in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 6>

<item 7>
2016 Wimbledon Championships
Novak Djokovic was the two - time defending champion in the Gentlemen's Singles, but he lost in the third round to Sam Querrey, ending a 30 - match winning
streak in Grand Slams and Djokovic's hopes of becoming the first man to achieve the golden calendar slam. The Gentlemen's Singles title was won by Andy Murray.
Serena Williams successfully defended her Ladies' Singles title and equaled Steffi Graf's Open Era record of 22 major singles titles.
</item 7>

<item 8>
2017 Wimbledon Championships – Men's Singles
Roger Federer achieved his record eighth Wimbledon and 19th Grand Slam men's singles title, defeating Marin Čilić in the final, 6 -- 3, 6 -- 1, 6 -- 4. Federer
thus became the only male player to win the Wimbledon singles title eight times, as well as only the second man in the Open era, after Björn Borg in 1976, to
win Wimbledon without losing a set. This was Federer's 70th appearance at a Grand Slam, tying the record for male players and a record - breaking 11th men's
singles final at the same Grand Slam tournament. In addition, by virtue of his third - round win over Mischa Zverev, Federer won his 317th Grand Slam singles
match, surpassing Serena Williams' record of 316 match wins and giving him the all - time record for the most Grand Slam singles wins by any player, male or
female. The tournament marked the fifth time that Nadal and Federer won the French Open and Wimbledon respectively in the same year.
</item 8>

<item 9>
2018 Wimbledon Championships
2018 Wimbledon Championships Date 2 -- 15 July Edition 132nd Grand Slam (ITF) Draw 128S / 64D / 48XD Prize money £34,000,000 Surface Grass Location Church Road
SW19, Wimbledon, London,
</item 9>

<item 10>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him / her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top - ranked amateur players, professional players were prohibited from participating. This changed with the advent of the open era
in 1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia
Wade in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 10>
=== END ITEM id=9e1015b3334baac5 ===

=== ITEM id=85da793caded3b95 ===
Gold sentences and facts:
Sentence 0: Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a return train ticket to Venice.[citation needed]
  Fact 0.0: Pope Pius XII died on 9 October 1958.
  Fact 0.1: Following the death of Pope Pius XII, Roncalli watched the live funeral on his last full day in Venice, 11 October.
  Fact 0.2: Roncalli's journal was specifically concerned with the funeral and the abused state of the late pontiff's corpse.
  Fact 0.3: Roncalli left Venice for the conclave in Rome well aware that he was papabile.
  Fact 0.4: Roncalli was elected after eleven ballots to succeed the late Pius XII.
  Fact 0.5: Roncalli's election came as no surprise to him.
  Fact 0.6: Roncalli had arrived at the Vatican with a return train ticket to Venice.
Sentence 1: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 1.0: The Martyrdom of Saint Lawrence is a 1558 painting by Titian.
  Fact 1.1: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 1.2: The Martyrdom of Saint Lawrence impressed Philip II of Spain.
  Fact 1.3: Philip II of Spain commissioned a second version of the painting in 1567.
  Fact 1.4: The second version was made for the basilica at El Escorial.
Sentence 2: Malchiostro Annunciation is a painting by the Italian Renaissance artist Titian, completed around 1520, and housed in the Cathedral of Treviso, northern Italy.
  Fact 2.0: Malchiostro Annunciation is a painting by the Italian Renaissance artist Titian.
  Fact 2.1: Malchiostro Annunciation was completed around 1520.
  Fact 2.2: Malchiostro Annunciation is housed in the Cathedral of Treviso, northern Italy.

Retrieved items:
<item 1>
Malchiostro Annunciation
Malchiostro Annunciation is a painting by the Italian Renaissance artist Titian, completed around 1520, and housed in the Cathedral of Treviso, northern Italy.
</item 1>

<item 2>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 2>

<item 3>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 3>

<item 4>
Balbi Holy Conversation
Balbi Holy Conversation (, also known as Titian Madonna and Child with Sts Catherine and Dominic and a Donor) is an oil painting by the Italian late Renaissance
painter Titian, dated to around 1513, and now held at the Fondazione Magnani-Rocca in Traversetolo, near Parma, northern Italy.
</item 4>

<item 5>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 5>

<item 6>
Annunciation of Cortona
The Annunciation of Cortona is a panel-painting altarpiece or retable by Fra Angelico: once housed in the Church of Gesù of Cortona, it is now held at the Museo
Diocesano in Cortona.
</item 6>

<item 7>
The Entombment (Titian, 1559)
The Entombment is a 1559 painting by Titian, commissioned by Philip II of Spain. In this painting, Tizian uses the mature style characterized by the use of
broad brushwork and brilliant colours. The figure holding Christ body is Nicodemus, the Jewish elder that secretly visited Jesus at night to learn about his
teachings. The figure of Nicodemus bears the traits of the artist himself. This could have been inspired by Michelangelo's idea in his unfinished Pietà from
1550, depicting himself as Nicodemus, supporting the body of Christ displayed in the Cathedral in Florence. The stone sarcophagus where Christ body is placed is
decorated with depictions of Cain and Abel and the Sacrifice of Isaac - themes that according to the Christian faith predicted the sacrifice of Jesus.
</item 7>

<item 8>
Bartolini Salimbeni Annunciation
The Bartolini Salimbeni Annunciation (Italian: "Annunciazione Bartolini Salimbeni") is a painting by the Italian Gothic painter Lorenzo Monaco, completed just
before his death (1420–1424) and housed in the Bartolini Salimbeni Chapel of the church of Santa Trinita, Florence, Italy.
</item 8>

<item 9>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 9>

<item 10>
Rondanini Pietà
The Rondanini Pietà is a marble sculpture that Michelangelo worked on from 1552 until the last days of his life, in 1564. Several sources indicate that there
were actually three versions, with this one being the last. The name Rondanini refers to the fact that the sculpture stood for centuries in the courtyard at the
Palazzo Rondanini in Rome. Certain sources point out that biographer Giorgio Vasari had referred to this Pietà in 1550, suggesting that the first version may
already have been underway at that time. The work is now in the Museum of Rondanini Pietà of Sforza Castle in Milan.
</item 10>
=== END ITEM id=85da793caded3b95 ===

=== ITEM id=b04746dc3174ce4c ===
Gold sentences and facts:
Sentence 0: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 0.0: Charleston lost the status of state capital to Columbia in 1786.
  Fact 0.1: Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 0.2: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 0.3: The cotton gin made short-staple cotton profitable.
  Fact 0.4: Short-staple cotton was more easily grown in the upland areas.
  Fact 0.5: Cotton quickly became South Carolina's major export commodity.
  Fact 0.6: The Piedmont region was developed into cotton plantations.
  Fact 0.7: The sea islands and Lowcountry were already devoted to cotton plantations.
  Fact 0.8: Slaves were also the primary labor force within Charleston.
  Fact 0.9: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.
Sentence 1: Ocean Forest Country Club, also known as Ocean Forest Hotel and Country Club, is a historic country club and hotel located at Myrtle Beach in Horry County, South Carolina. The club and hotel were designed by an influential New York architect, Raymond Hood (1881-1934) and is an unusual example of Classical Revival architecture. Construction of the club began in 1926 and was completed in 1927. In addition to the hotel / club building, a 27-hole golf course was built in association with the club. It was designed by Robert White, a golf course designer and future president of the Professional Golfers' Association of America. The present 18-hole course dates to 1946.
  Fact 1.0: Ocean Forest Country Club is also known as Ocean Forest Hotel and Country Club.
  Fact 1.1: Ocean Forest Country Club is a historic country club and hotel.
  Fact 1.2: Ocean Forest Country Club is located at Myrtle Beach in Horry County, South Carolina.
  Fact 1.3: Raymond Hood (1881-1934) was an influential New York architect.
  Fact 1.4: Raymond Hood designed the Ocean Forest club and hotel.
  Fact 1.5: The Ocean Forest club and hotel are an unusual example of Classical Revival architecture.
  Fact 1.6: Construction of the Ocean Forest club began in 1926.
  Fact 1.7: Construction of the Ocean Forest club was completed in 1927.
  Fact 1.8: A 27-hole golf course was built in addition to the hotel/club building, in association with the club.
  Fact 1.9: Robert White designed the 27-hole golf course.
  Fact 1.10: Robert White was a golf course designer.
  Fact 1.11: Robert White was a future president of the Professional Golfers' Association of America.
  Fact 1.12: The present 18-hole golf course dates to 1946.
Sentence 2: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 2.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 2.1: The population of Forest Acres was 10,361 at the 2010 census.
  Fact 2.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 3: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 3.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 3.1: WWNQ serves the Columbia, South Carolina market.
  Fact 3.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 3.3: WWNQ broadcasts a country music format branded as 94.3 The Dude.

Retrieved items:
<item 1>
Forest Acres, South Carolina
Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South
Carolina, Metropolitan Statistical Area.
</item 1>

<item 2>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 2>

<item 3>
Clemson–South Carolina rivalry
College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia
Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
</item 3>

<item 4>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 4>

<item 5>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 5>

<item 6>
Lexington, Illinois
Lexington is a city in McLean County, Illinois, United States. The population was 2,060 at the 2010 census. There are two theories regarding the etymology of
the city name. One says it was named for the Battle of Lexington, where General Gridley's father fought. and the other that it was named for the home town of
James Brown, the town's co-founder.
</item 6>

<item 7>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 7>

<item 8>
Columbia Bar
The Columbia Bar, also frequently called the Columbia River Bar, is a system of bars and shoals at the mouth of the Columbia River spanning the U.S. states of
Oregon and Washington. The bar is about 3 miles (5 km) wide and 6 miles (10 km) long.
</item 8>

<item 9>
Ocean Forest Country Club
Ocean Forest Country Club, also known as Ocean Forest Hotel and Country Club, is a historic country club and hotel located at Myrtle Beach in Horry County,
South Carolina. The club and hotel were designed by an influential New York architect, Raymond Hood (1881-1934) and is an unusual example of Classical Revival
architecture. Construction of the club began in 1926 and was completed in 1927. In addition to the hotel / club building, a 27-hole golf course was built in
association with the club. It was designed by Robert White, a golf course designer and future president of the Professional Golfers' Association of America. The
present 18-hole course dates to 1946.
</item 9>

<item 10>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 10>
=== END ITEM id=b04746dc3174ce4c ===

=== ITEM id=b34edff775566a29 ===
Gold sentences and facts:
Sentence 0: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 0.0: The Tucson metro area is served by many local television stations.
  Fact 0.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 0.2: The Tucson DMA has 433,310 homes.
  Fact 0.3: The Tucson DMA's homes are 0.39% of the total U.S.
  Fact 0.4: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 0.5: KVOA 4 is a major television station serving Tucson and is an NBC network station.
  Fact 0.6: KGUN 9 is a major television station serving Tucson and is an ABC network station.
  Fact 0.7: KMSB-TV 11 is a major television station serving Tucson and is a Fox network station.
  Fact 0.8: KOLD-TV 13 is a major television station serving Tucson and is a CBS network station.
  Fact 0.9: KTTU 18 is a major television station serving Tucson and is a My Network TV station.
  Fact 0.10: KWBA 58 is a major television station serving Tucson and is a The CW station.
  Fact 0.11: KUAT-TV 6 is a PBS affiliate.
  Fact 0.12: KUAT-TV 6 is run by the University of Arizona.
  Fact 0.13: KUAS 27 is a sister station of KUAT-TV 6.
  Fact 0.14: KUAS 27 is run by the University of Arizona.
Sentence 1: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 1.0: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona.
  Fact 1.1: Pima County Natural Resources, Parks and Recreation manages the natural resources within Pima County.
  Fact 1.2: Pima County Natural Resources, Parks and Recreation manages the parks within Pima County.
  Fact 1.3: Pima County Natural Resources, Parks and Recreation manages the recreation offerings within Pima County.
  Fact 1.4: The Pima County area managed by Pima County Natural Resources, Parks and Recreation includes Tucson, Arizona.
Sentence 2: Helvetia is a populated place in Pima County, Arizona, that was settled in 1891 and abandoned in the early 1920s. Helvetia is an ancient name for Switzerland.
  Fact 2.0: Helvetia is a populated place in Pima County, Arizona.
  Fact 2.1: Helvetia was settled in 1891.
  Fact 2.2: Helvetia was abandoned in the early 1920s.
  Fact 2.3: Helvetia is an ancient name for Switzerland.

Retrieved items:
<item 1>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 1>

<item 2>
Plymouth
Plymouth is the regional television centre of BBC South West. A team of journalists are headquartered at Plymouth for the ITV West Country regional station,
after a merger with ITV West forced ITV Westcountry to close on 16 February 2009. The main local newspapers serving Plymouth are The Herald and Western Morning
News with Radio Plymouth , BBC Radio Devon, Heart South West , and Pirate FM being the main local radio stations.
</item 2>

<item 3>
Lake Helena
Lake Helena is a body of water along Prickly Pear Creek in the Helena Valley of Lewis and Clark County in southwestern Montana. It is in size and is above sea
level.
</item 3>

<item 4>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 4>

<item 5>
Helvetia, Arizona
Helvetia is a populated place in Pima County, Arizona, that was settled in 1891 and abandoned in the early 1920s. Helvetia is an ancient name for Switzerland.
</item 5>

<item 6>
WHVW
WHVW (950 AM) is a radio station licensed to Hyde Park, New York that is noted for its eclectic format based on old-fashioned blues, jazz, country and Americana
music. In a time of corporate ownership of broadcast outlets, it is also one of only three Hudson Valley radio stations that are independently owned - the other
two being WTBQ in Warwick and WDST in Woodstock. WHVW broadcasts on 950 kHz with a power of 500 watts daytime and 57 watts nighttime from a tower located off
Route 9G in the Town of Hyde Park. Its studios are located at 316 Main Street in Poughkeepsie, New York.
</item 6>

<item 7>
WXBX
WXBX is an Oldies formatted broadcast radio station (95.3 FM) licensed to Rural Retreat, Virginia, serving the Wytheville and Wythe County, Virginia area. WXBX
is owned and operated by Three Rivers Media Corporation.
</item 7>

<item 8>
Phoenix (German TV station)
Phoenix (stylised as phoenıx) is a German free-to-air television channel which is operated jointly by public-service broadcasters ARD and ZDF. It broadcasts
documentaries, news, special events coverage and discussion programmes. Phoenix's headquarters are in Bonn, the former West German capital.
</item 8>

<item 9>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 9>

<item 10>
WHKP
WHKP is a radio station broadcasting at 1450 on the AM dial in Hendersonville, North Carolina. The call letters stand for Where the Heavens Kiss the Peaks.
</item 10>
=== END ITEM id=b34edff775566a29 ===

=== ITEM id=11e486c40fdedb43 ===
Gold sentences and facts:
Sentence 0: núi Cẩn is a mountain of the Xuân Sơn National Park in Phú Thọ Province in northern Vietnam. It is the third highest point in the park at 1144 metres. The Park also contains núi Voi and núi Ten.
  Fact 0.0: Núi Cẩn is a mountain of the Xuân Sơn National Park in Phú Thọ Province in northern Vietnam.
  Fact 0.1: Núi Cẩn is the third highest point in the park.
  Fact 0.2: Núi Cẩn is 1144 metres high.
  Fact 0.3: The Park also contains núi Voi.
  Fact 0.4: The Park also contains núi Ten.
Sentence 1: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 1.0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam.
  Fact 1.1: The South Central Coast consists of the independent municipality of Đà Nẵng and seven other provinces.
  Fact 1.2: The two southern provinces of the South Central Coast, Ninh Thuận and Bình Thuận, are sometimes seen as part of the Southeast region.
  Fact 1.3: The Paracel Islands (Hoàng Sa District) are part of the South Central Coast region.
  Fact 1.4: The Spratly Islands (Trường Sa District) are part of the South Central Coast region.
Sentence 2: Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
  Fact 2.0: Bon 'John' Phan was born on October 10, 1974, in Da Nang, Vietnam.
  Fact 2.1: Bon 'John' Phan is a Vietnamese-American professional poker player.
  Fact 2.2: Bon 'John' Phan is based in Stockton, California.
  Fact 2.3: Bon 'John' Phan is a two-time World Series of Poker bracelet winner.
  Fact 2.4: Bon 'John' Phan is a winner of the World Poker Tour Championships.
  Fact 2.5: Bon 'John' Phan is a four-time final tablist of the World Poker Tour Championships.

Retrieved items:
<item 1>
Ban Kenpha
Ban Kenpha is a village in Houaphanh Province, northeastern Laos. It is to the northeast of Vieng Kham, not far from Muang Xon.
</item 1>

<item 2>
Graph query row:
entity: Mount Cẩn
relationship: LOCATED_IN
related: Xuân Sơn National Park
</item 2>

<item 3>
David A. Johnston
David Alexander Johnston (December 18, 1949 – May 18, 1980) was an American United States Geological Survey (USGS) volcanologist who was killed by the 1980
eruption of Mount St. Helens in Washington. A principal scientist on the USGS monitoring team, Johnston was killed in the eruption while manning an observation
post away on the morning of May 18, 1980. He was the first to report the eruption, transmitting "Vancouver! Vancouver! This is it!" before he was swept away by
a lateral blast. Despite a thorough search, Johnston's body was never found, but state highway workers discovered remnants of his USGS trailer in 1993.
</item 3>

<item 4>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 4>

<item 5>
Graph query row:
entity: Bon "John" Phan
relationship: LOCATED_IN
related: Stockton
</item 5>

<item 6>
John Phan
Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time
World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
</item 6>

<item 7>
Graph query row:
entity: Bon "John" Phan
relationship: RELATED_TO
related: Da Nang
</item 7>

<item 8>
Graph query row:
entity: Phú Thọ Province
relationship: LOCATED_IN
related: Northeast region
</item 8>

<item 9>
Mount Cẩn
núi Cẩn is a mountain of the Xuân Sơn National Park in Phú Thọ Province in northern Vietnam. It is the third highest point in the park at 1144 metres. The Park
also contains núi Voi and núi Ten.
</item 9>

<item 10>
Mueang Phan
Mueang Phan () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 19,326 people.
The "tambon" contains 25 villages.
</item 10>
=== END ITEM id=11e486c40fdedb43 ===

=== ITEM id=40b91590f6255f08 ===
Gold sentences and facts:
Sentence 0: Violante is an oil painting attributed to Titian, dated to around 1515 and now held at the Kunsthistorisches Museum in Vienna.
  Fact 0.0: Violante is an oil painting attributed to Titian.
  Fact 0.1: Violante is dated to around 1515.
  Fact 0.2: Violante is now held at the Kunsthistorisches Museum in Vienna.
Sentence 1: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 1.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 1.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 1.2: The Black Death ravaged Europe for three years before it continued on into Russia.
  Fact 1.3: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 1.4: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 1.5: The plague epidemics reduced London's population by 10 to 30% during those years.
  Fact 1.6: Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664.
  Fact 1.7: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 1.8: The plague of 1576–77 killed 50,000 in Venice, almost a third of the population.
  Fact 1.9: Late outbreaks in central Europe included the Italian Plague of 1629–1631.
  Fact 1.10: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 1.11: The Great Plague of Vienna occurred in 1679.
  Fact 1.12: Over 60% of Norway's population died in 1348–50.
  Fact 1.13: The last plague outbreak ravaged Oslo in 1654.
Sentence 2: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 2.0: The Martyrdom of Saint Lawrence is a 1558 painting by Titian.
  Fact 2.1: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 2.2: The painting so impressed Philip II of Spain that he commissioned a second version in 1567.
  Fact 2.3: The second version was commissioned for the basilica at El Escorial.

Retrieved items:
<item 1>
Violante (Titian)
Violante is an oil painting attributed to Titian, dated to around 1515 and now held at the Kunsthistorisches Museum in Vienna.
</item 1>

<item 2>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 2>

<item 3>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 3>

<item 4>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or the Plague, was one of the most devastating pandemics in human history, resulting in the
deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in several
forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects on the
course of European history.
</item 4>

<item 5>
Black Death
It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of
reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary
by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually
extrapolated from figures from the clergy.
</item 5>

<item 6>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 6>

<item 7>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 7>

<item 8>
Black Death
In 1348, the plague spread so rapidly that before any physicians or government authorities had time to reflect upon its origins, about a third of the European
population had already perished. In crowded cities, it was not uncommon for as much as 50% of the population to die. The disease bypassed some areas, and the
most isolated areas were less vulnerable to contagion. Monks and priests were especially hard hit since they cared for victims of the Black Death.
</item 8>

<item 9>
Black Death
The Black Death is thought to have originated in the arid plains of Central Asia, where it then travelled along the Silk Road, reaching Crimea by 1343. From
there, it was most likely carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships. Spreading throughout the
Mediterranean and Europe, the Black Death is estimated to have killed 30 -- 60% of Europe's total population. In total, the plague may have reduced the world
population from an estimated 450 million down to 350 -- 375 million in the 14th century. The world population as a whole did not recover to pre-plague levels
until the 17th century. The plague recurred occasionally in Europe until the 19th century.
</item 9>

<item 10>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or simply the Plague, was one of the most devastating pandemics in human history, resulting
in the deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in
several forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects
on the course of European history.
</item 10>
=== END ITEM id=40b91590f6255f08 ===

=== ITEM id=74b4950ebd050bec ===
Gold sentences and facts:
Sentence 0: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 0.0: Serbian is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 0.1: Serbian is the official language of Serbia.
  Fact 0.2: Serbian is co-official in the territory of Kosovo.
  Fact 0.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 0.4: Serbian is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population.
  Fact 0.5: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
Sentence 1: Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of their time in political debates,advertisements and political parties programs.
  Fact 1.0: Media in Pristina have followed all elections held in Kosova.
  Fact 1.1: Media in Pristina had a great impact on the Kosova local elections of 2013.
  Fact 1.2: In the Kosova local elections of 2013, media in Pristina dedicated most of their time to political debates, advertisements and political parties' programs.
Sentence 2: Olivera Marković (née Đorđević; ; 3 May 1925 – 2 July 2011) was a Serbian actress. She appeared in 170 films and television shows between 1946 and 2005. She won the Golden Arena for Best Actress in 1964 for her role in "Službeni položaj".
  Fact 2.0: Olivera Marković was born Đorđević.
  Fact 2.1: Olivera Marković was born on 3 May 1925 and died on 2 July 2011.
  Fact 2.2: Olivera Marković was a Serbian actress.
  Fact 2.3: Olivera Marković appeared in 170 films and television shows between 1946 and 2005.
  Fact 2.4: Olivera Marković won the Golden Arena for Best Actress in 1964.
  Fact 2.5: Olivera Marković won the Golden Arena for her role in 'Službeni položaj'.

Retrieved items:
<item 1>
Olivera Katarina
As a child, Olivera Katarina attended piano and ballet lessons. In 1959, she went to Paris and enrolled the Alliance Française school in order to improve her
French language skills. Olivera Katarina initially enrolled the University of Belgrade Faculty of Law before switching to the Faculty of Dramatic Arts. Among
her mates at the Faculty of Dramatic Arts were Milena Dravić and Petar Kralj.
</item 1>

<item 2>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 2>

<item 3>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 3>

<item 4>
Communications in Somalia
The Mogadishu-based Somali National Television is the principal national public service broadcaster. On March 18, 2011, the Ministry of Information of the
Transitional Federal Government began experimental broadcasts of the new TV channel. After a 20-year hiatus, the station was shortly thereafter officially
re-launched on April 4, 2011. SNTV broadcasts 24 hours a day, and can be viewed both within Somalia and abroad via terrestrial and satellite platforms.
</item 4>

<item 5>
Media in Pristina
Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of
their time in political debates,advertisements and political parties programs.
</item 5>

<item 6>
San Marino–Serbia relations
San Marino has an embassy in Belgrade while Serbia covers San Marino from an embassy in Rome. The Ambassador of San Marino to Serbia is Ubaldo Livolsi. The
Ambassador of Serbia to Italy accredited on non-residential basis to San Marino is Sanda Rašković Ivić. Ambassador Livolsi presented his Letters of Credence on
February 2, 2005.
</item 6>

<item 7>
Olivera Marković
Olivera Marković (née Đorđević; ; 3 May 1925 – 2 July 2011) was a Serbian actress. She appeared in 170 films and television shows between 1946 and 2005. She won
the Golden Arena for Best Actress in 1964 for her role in "Službeni položaj".
</item 7>

<item 8>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 8>

<item 9>
Banja Monastery
Banja Monastery () is a Serbian Orthodox Monastery located near Priboj, Serbia. Monastery Banja presents Cultural Monument of Exceptional Importance in Serbia.
</item 9>

<item 10>
Stadion Grbavica
Grbavica Stadium is located in Grbavica, Sarajevo, Bosnia and Herzegovina. The football stadium has terraces close to the pitch and it is the home stadium of FK
Željezničar Sarajevo and one of two stadiums of the national football team of Bosnia and Herzegovina. The stadium has a capacity to hold 13,785 seated
spectators, with more room for standing spectators under South stands (capacity up to 16,000). Grbavica Stadium is also known as "Dolina ćupova" (en. Plain of
Jars).
</item 10>
=== END ITEM id=74b4950ebd050bec ===

=== ITEM id=4db1f306365f81e8 ===
Gold sentences and facts:
Sentence 0: Iscah ( – "Yiskāh"; ) is the daughter of Haran and the niece of Abraham in the Book of Genesis. The passage in which Iscah is mentioned is extremely brief. As a result rabbinical scholars have developed theories to explain it, typically adopting the claim that Iscah was an alternate name for Sarah (Sarai), the wife of Abraham, particularly that it denoted her role as a prophetess.
  Fact 0.0: Iscah is the daughter of Haran
  Fact 0.1: Iscah is the niece of Abraham in the Book of Genesis
  Fact 0.2: The passage in which Iscah is mentioned is extremely brief
  Fact 0.3: As a result, rabbinical scholars have developed theories to explain Iscah
  Fact 0.4: Rabbinical scholars typically adopt the claim that Iscah was an alternate name for Sarah (Sarai), the wife of Abraham
  Fact 0.5: The rabbinical claim holds that the name Iscah denoted Sarah's role as a prophetess
Sentence 1: Keturah (Hebrew: קְטוּרָה ‎, Modern Ktura, Tiberian Qəṭûrā; possibly meaning ``incense '') was a concubine and wife of the Biblical patriarch Abraham. According to the Book of Genesis, Abraham married Keturah after the death of his first wife, Sarah. Abraham and Keturah had six sons.
  Fact 1.0: Keturah was a concubine and wife of the Biblical patriarch Abraham
  Fact 1.1: Keturah's name possibly means 'incense'
  Fact 1.2: According to the Book of Genesis, Abraham married Keturah after the death of his first wife, Sarah
  Fact 1.3: Abraham and Keturah had six sons

Retrieved items:
<item 1>
Incest in the Bible
In ancient times, tribal nations preferred endogamous marriage -- marriage to one's relatives; the ideal marriage was usually that to a cousin, and it was often
forbidden for an eldest daughter to even marry outside the family. Marriage to a half - sister, for example, is considered incest by most nations today, but was
common behaviour for Egyptian pharaohs; similarly, the Book of Genesis portrays Sarah as marrying Abraham, her half - brother, without criticising the close
genetic relationship between them, and the Book of Samuel treats the marriage of a royal prince to his half - sister as unusual, rather than wicked.
</item 1>

<item 2>
Chaya Mushka Schneersohn
Chaya Mushka Schneersohn was the daughter of Rabbi Dovber Schneuri, the second Rebbe of the Chabad Hasidic movement, and the wife of Rabbi Menachem Mendel
Schneersohn the third Rebbe.
</item 2>

<item 3>
Enoch Arden law
The Enoch Arden law is a legal precedent in the United States that grants a divorce or a legal exemption so that a person can remarry, if his or her spouse has
been absent without explanation for a certain number of years, typically seven.
</item 3>

<item 4>
Sigrid Brahe
Sigrid Brahe was the daughter of count Per Brahe the Elder and Beata Stenbock and niece of queen dowager Catherine Stenbock, and sister of Erik Brahe
(1552–1614), Gustaf Brahe (1558–1615), Margareta Brahe (1559–1638), Magnus Brahe (1564–1633) and Abraham Brahe (1569–1630). After the death of queen Catherine
Jagiellon in 1583, king John III of Sweden had plans to marry her, but gave up the plan in consideration for the opposition of his siblings and instead married
Gunilla Bielke in 1585. Instead, her family engaged her to count Erik Bielke af Åkerö upon the wish of the family and queen Gunilla Bielke. The engagement was
made against the will of Sigrid Brahe, who was in love with baron Johan Nilsson Gyllenstierna.
</item 4>

<item 5>
Sarah Burney
Sarah Harriet Burney (29 August 1772 – 8 February 1844) was an English novelist, the daughter of musicologist and composer Charles Burney, and half-sister of
the novelist and diarist Frances Burney (Madame d'Arblay). She had some intermittent success with her novels.
</item 5>

<item 6>
Hagar (disambiguation)
Hagar is a biblical person in the Book of Genesis, handmaid of Sarah (the first wife of Abraham) and mother of Abraham's son Ishmael.
</item 6>

<item 7>
Aragorn
2931 Death 1 March, F.A. 120 (age 210) Once Owned Andúril Ring of Barahir Sceptre of Annúminas Notable Aliases Elessar (Elfstone) Telcontar (``Strider '')
Thorongil (`` Eagle of the Star'') Estel (``Hope '') Family Spouse (s) Arwen Parentage Arathorn II and Gilraen; Elrond (foster father) Children Eldarion, at
least two daughters Other Notable Relations Isildur Anárion Elendil Elros Book Appearances The Fellowship of the Ring The Two Towers The Return of the King
Portrayed By Viggo Mortensen Major character in The Fellowship of the Ring The Two Towers The Return of the King Portrayals in adaptations The Lord of the
Rings: The Fellowship of the Ring (film) The Lord of the Rings: The Two Towers (film) The Lord of the Rings: The Return of the King (film)
</item 7>

<item 8>
Aeson
During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias
murdered their infant son Promachus.
</item 8>

<item 9>
Sarah
Sarah or Sara is a matriarch in the Hebrew Bible, who is the wife of Abraham and the mother of Isaac. She is described once as Abraham's sister, and another
time as his half -- sister, each in a context where Abraham is dealing with a ruler whom Abraham fears will take her.
</item 9>

<item 10>
Iscah
Iscah ( – "Yiskāh"; ) is the daughter of Haran and the niece of Abraham in the Book of Genesis. The passage in which Iscah is mentioned is extremely brief. As a
result rabbinical scholars have developed theories to explain it, typically adopting the claim that Iscah was an alternate name for Sarah (Sarai), the wife of
Abraham, particularly that it denoted her role as a prophetess.
</item 10>

<item 11>
Han dynasty
The Han-era family was patrilineal and typically had four to five nuclear family members living in one household. Multiple generations of extended family
members did not occupy the same house, unlike families of later dynasties. According to Confucian family norms, various family members were treated with
different levels of respect and intimacy. For example, there were different accepted time frames for mourning the death of a father versus a paternal uncle.
Arranged marriages were normal, with the father's input on his offspring's spouse being considered more important than the mother's. Monogamous marriages were
also normal, although nobles and high officials were wealthy enough to afford and support concubines as additional lovers. Under certain conditions dictated by
custom, not law, both men and women were able to divorce their spouses and remarry.
</item 11>

<item 12>
Keturah
Keturah (Hebrew: קְטוּרָה ‎, Modern Ktura, Tiberian Qəṭûrā; possibly meaning ``incense '') was a concubine and wife of the Biblical patriarch Abraham. According
to the Book of Genesis, Abraham married Keturah after the death of his first wife, Sarah. Abraham and Keturah had six sons.
</item 12>

<item 13>
Harriet Arbuthnot
Born into the periphery of the British aristocracy and married to a politician and member of the establishment, she was perfectly placed to meet all the key
figures of the Regency and late Napoleonic eras. Recording meetings and conversations often verbatim, she has today become the "Mrs. Arbuthnot" quoted in many
biographies and histories of the era. Her observations and memories of life within the British establishment are not confined to individuals but document
politics, great events and daily life with an equal attention to detail, providing historians with a clear picture of the events described. Her diaries were
themselves finally published in 1950 as The Journal of Mrs Arbuthnot.
</item 13>

<item 14>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 14>

<item 15>
Ellen Hamlin
Ellen Vesta Emery Hamlin (September 14, 1835 – February 1, 1925) was the second wife of Vice President Hannibal Hamlin who served in the first term of the
administration of President Abraham Lincoln. They were married a year after the death of his first wife Sarah Jane Emery in 1855 who was also her half-sister.
She had two children with Hannibal Hamlin: Hannibal Emery, who later became the attorney general of Maine, and Frank. Hamlin also had four children from his
first marriage: George Hamlin, Charles Hamlin, Cyrus Hamlin, and Sarah Hamlin Batchelder.
</item 15>

<item 16>
Lilian Turner
Lilian Turner (21 August 1867 – 25 August 1956), born Lilian Wattnall Burwell, was the elder sister of Ethel Turner and the daughter of Bennett George and Sarah
Jane Burwell. Bennett George Burwell died when Lilian was still a young child, and her mother married a widower, Henry Turner, a year later. Both Lilian and
Ethel would later take their step-father's name for their professional writing careers. Sarah and Henry had a daughter, Jeannie Rose (born 1873), but Henry died
suddenly in 1878. The following year, Sarah took her three daughters to Australia, where she met and married Charles Cope in Sydney.
</item 16>

<item 17>
Artystone
Artystone (Greek Ἀρτυστώνη "Artystone"; Elamite "Ir-taš-du-na", "Ir-da-iš-du-na"; from Old Persian *"Artastūnā", "pillar of Arta, the deified true") was a
Persian princess, daughter of king Cyrus the Great, and sister or half-sister of Cambyses II, Atossa and Smerdis (Bardiyā). Along with Atossa and her niece
Parmys, Artystone married king Darius I. It is argued that by marrying the female offspring of Cyrus, the founder of the empire, the new king aimed to prevent
his rule from being contested.
</item 17>

<item 18>
Hetepheres II
During the reign of Khufu, Hetepheres II married her brother, the Crown Prince Kawab, with whom she had at least one child, a daughter named Meresankh III.
After the death of her first husband, she married another of her brothers, Djedefra who later succeeded Khufu as king of Egypt.
</item 18>

<item 19>
Hamaar Sautan Hamaar Saheli
Hamaar Sautan Hamaar Saheli follows the journey of two women in rural North India. Chanda is a lively tribal girl who is forcefully married off by her alcoholic
father to the elder, womanizing Thakur Nirbhay Singh. After marriage, Chanda discovers that Nirbhay is already married to the docile and submissive Asha. This
is a story of how the two women unite to fight against the man who has deceived them both.
</item 19>

<item 20>
Roza Eskenazi
Eskenazi was born Sarah Skinazi to an impoverished Sephardic Jewish family in Istanbul, in the Constantinople Vilayet of the Ottoman Empire. Throughout her
career she hid her real date of birth, and claimed to have been born in 1910. In fact, she was at least a decade older, and was likely born sometime between
1895 and 1897. Her father, Avram Skinazi, was a rag dealer. In addition to Roza, he and his wife Flora had two sons, Nisim, the eldest, and Sami.
</item 20>

<item 21>
Sarahan
Sarahan is a small village in Himachal Pradesh of India. It is the site of the Bhimakali Temple, originally known as Bhimadevi Temple (Bhīmā Kālī), dedicated to
the mother goddess Bhimakali, presiding deity of the rulers of the former Bushahr State. The temple is situated about 170 kilometres from Shimla and is one of
51 Shakti Peethas. The village is known as the "gateway of Kinnaur" it being near the old Indo-Tibetan Road. Seven kilometers below (17 km by road) Sarahan is
the river Satluj. Sarahan is identified with the Shonitpur mentioned in Puranas.
</item 21>

<item 22>
Esther
Esther Queen of Persia Queen Esther (1879) by Edwin Long Queen of Persia Reign c. 479 -- c. 465 BC Coronation c. 479 Predecessor Vashti Hadassah c. 492 BC
Achaemenid Empire Burial Hamadan, Iran Spouse King Xerxes I of Persia House Persia Father Abihail (biological), Mordecai (adoptive) Religion Judaism
</item 22>

<item 23>
Menucha Rochel Slonim
"Rebbetzin" Menucha Rochel Slonim (1798–1888) was a daughter of Rabbi Dovber Schneuri, the second Rebbe of the Chabad Hasidic dynasty. She is regarded a
matriarch to the Chabad dynasty as well as Hebron's Jewish population in general.
</item 23>

<item 24>
Ribal al-Assad
Ribal al-Assad was born in Damascus, the 13th of 16 siblings. He is the son of Rifaat al-Assad and his third wife Line Al-Khayer, sister in law of the late
Saudi king Abdullah bin Abdulaziz, and is thus a member of the al-Assad family. His father, Rifaat al-Assad, a younger brother of the late President Hafez
Al-Assad, was a powerful security chief and commander of the Defense Companies, who was responsible for the 1982 Hama massacre. After attempting a coup d'état,
he and his family went into exile in France, then the UK. Ribal, at the age of 9, and his family then moved to Paris, where he continued to live until the age
of 16. At the age of 16, Ribal al-Assad began High School in New York and Houston, before attending university in Boston.
</item 24>

<item 25>
Hagar
Hagar (/ heɪˈɡɑːr / hay - GAR; Hebrew: הָגָר, Modern Hagar, Tiberian Hāgār, of uncertain origin Arabic: هاجر ‎ ‎ Hājar; Latin: Agar) is a biblical person in the
Book of Genesis. She was an Egyptian handmaid of Sarai (Sarah), who gave her to Abraham to bear a child. The product of the union was Abraham's firstborn,
Ishmael, the progenitor of the Ishmaelites. Various commentators have connected her to the Hagrites, perhaps as their eponymous ancestor.
</item 25>

<item 26>
Ashur-nirari V
Ashur-nirari V was a son of Adad-nirari III, and preceded by his brother, Ashur-dan III. He inherited a difficult situation from his predecessor. The Assyrian
rulership was severely limited by the influence of court dignitaries, particularly that of Shamshi-ilu, who was the commander-in-chief (turtanu). According to
the eponym canon, for four years the king was compelled to stay "in the land." It was customary for the Assyrian king to campaign every year, and such an
indication usually meant the kingship had been seriously weakened. In his fourth and fifth regnal years, however, he campaigned to Namri (Namar). In 746 BC, a
revolt broke out again, and in the following year the throne was seized by Tiglath-Pileser III, who may have been his brother or his son, or, alternatively, a
usurper with no relationship to the previous royal house at all.
</item 26>

<item 27>
Mildburh
Mildburh was a daughter of Merewalh, King of the Mercian sub-kingdom of Magonsaete, and Domne Eafe. She was the older sister of Saint Mildrith and Saint
Mildgytha. The three sisters have been likened to the three theological virtues: Milburh to faith, Mildgytha to hope, and Mildrith to charity.
</item 27>

<item 28>
Sarah Osborne
All three women were considered social outcasts, albeit for different reasons. Tituba was an enslaved woman for Samuel Parris and his family; she and Sarah Good
were both poor women, whereas Osborne was not. Osborne had not attended church in almost three years due to a long illness, and was still dealing with legal
issues with the Putnam family. The accusations against Osborne likely were the product of powerful suggestions from the Putnam family. The warrant for Sarah
Osborne's arrest was written for March 1, 1692. She was to be placed in the Boston jails for the duration of her examinations and trials and was sent to Boston
along with Tituba and Sarah Good on March 7th, 1692. During her examinations, she claimed she was innocent and denied being involved with evil spirits or
hurting the children. She did not confess, nor did she accuse anyone else. This contrasts Tituba's account, who confessed to witchcraft and claimed that Osborne
and Sarah Good participated in witchcraft with her. Osborne died in jail on May 10, 1692, believed to have been 49 years of age.
</item 28>

<item 29>
Fastrada
Fastrada became the third wife of Charlemagne, marrying him in October 783 at Worms, Germany, a few months after Queen Hildegard’s death. A probable reason
behind the marriage was to solidify a Frankish alliance east of the Rhine when Charles was still fighting the Saxons.
</item 29>

<item 30>
Temperance "Bones" Brennan
Brennan is best friends with her coworker, Angela, saying in the 6th - season premiere she loves Angela ``like a sister ''and is going to be an aunt to Hodgins'
and Angela's newborn child. It is revealed at the end of the season six finale`` The Change in the Game'' that Brennan is pregnant and the father is Booth.
</item 30>

<item 31>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 31>

<item 32>
Gomer
Gomer (גֹּמֶר, Standard Hebrew "Gómer", Tiberian Hebrew "Gōmer", ; ) was the eldest son of Japheth (and of the Japhetic line), and father of Ashkenaz, Riphath,
and Togarmah, according to the "Table of Nations" in the Hebrew Bible (Genesis 10).
</item 32>

<item 33>
Sarah Stewart (author)
Sarah Stewart (born 1939) is an American author of children's books. She is married to David Small and lives in a manor house in Mendon, Michigan.
</item 33>

<item 34>
Alyson Hannigan
Hannigan was born in Washington, D.C., the only child of Emilie (Posner) Haas, a real estate agent, and Alan Hannigan, a Teamsters trucker. Her father is of
Irish ancestry and her mother is Jewish.
</item 34>

<item 35>
Ahmose-Henuttamehu
Ahmose-Henuttamehu was a daughter of Pharaoh Seqenenre Tao by his sister-wife Ahmose Inhapy. She was probably married to her half-brother Pharaoh Ahmose I,
since her titles include King’s Wife ("hmt-nisw"), Great King’s Wife ("hmt-niswt-wrt"), King’s Daughter ("s3t-niswt") and King’s Sister ("snt-niswt").
Ahmose-Henuttamehu was a half-sister to the Great Royal Wife and God's Wife of Amun Ahmose-Nefertari.
</item 35>

<item 36>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 36>

<item 37>
An-Nasir Dawud
An-Nasir Dawud was the son of Al-Mu'azzam, the Ayyubid Sultan of Damascus from 1218 to 1227. On his father's death, An-Nasir succeeded, but soon faced
opposition from his uncle, Al-Kamil of Egypt, who made war on him, conquering Jerusalem and Nablus. An-Nasir appealed for help to his other uncle, Al-Ashraf,
ruler of Harran. Al-Ashraf, however, betrayed his nephew, coming to an agreement with Al-Kamil to divide An-Nasir's lands between them - Al-Ashraf would take
Damascus and the north, while Al-Kamil took control of Palestine.
</item 37>

<item 38>
Banu Amela
They trace their genealogy back to Amela bin Saba'a bin Yashjeb bin Ya'arib bin Qahtan who left Yemen after the fourth destruction of the Marib Dam around 200
B.C. They dwelled in Jordan and Syria settling the southern highlands and eastern valley of modern Lebanon.
</item 38>

<item 39>
Lot's wife
In the Bible, Lot's wife is a figure first mentioned in Genesis 19. The Book of Genesis describes how she became a pillar of salt after she looked back at
Sodom. She is called ``Ado ''or`` Edith'' in some Jewish traditions, but is not named in the Bible. She is also referred to in the deuterocanonical books at
Wisdom 10: 7 and the New Testament at Luke 17: 32. Islamic accounts also talk about the wife of Prophet Lut (Lot) when mentioning 'People of Lut'.
</item 39>

<item 40>
Gideon Mer
Gideon Mer (, born 1894 in Panevėžys, died 22 March 1961 in Rosh Pinna) was an Israeli scientist whose work was mostly concerned with the eradication of
malaria. He was the father of Arna Mer-Khamis and the grandfather of Juliano Mer-Khamis.
</item 40>

<item 41>
Margaret Knox
Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17
years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
</item 41>

<item 42>
Hans Jacob Hess
John Jacob Hess was born in Wald, Zurich, Switzerland on May 17, 1584 to Hans Heinrich Hess, a bailiff, (1534–1587) and Adelheid Kuntz (1546–1585). He had eight
older full siblings: Margaretha, Christian, Matheus, Hans, Elsy, Margaretha, Heinrich, and Dorothea; five older half-siblings from his father's first two
marriages: Adelheid, Barbara, Veronica, Catharina and Anna; and one younger half-brother, Hans, from his father's fourth marriage.
</item 42>

<item 43>
Wife of Manoah
The wife of Manoah is an unnamed figure the Book of Judges. She is introduced in Judges 13:2 as barren woman. The angel of the Lord appears to her and tells her
she will have a son. She later gives birth to Samson.
</item 43>

<item 44>
Book of Ruth
The Book of Ruth (Hebrew: מגילת רות ‎, Megilath Ruth, ``the Scroll of Ruth '', one of the Five Megillot) is included in the third division, or the Writings
(Ketuvim), of the Hebrew Bible; in most Christian canons it is treated as a history book and placed between Judges and 1 Samuel, as it is set`` in the days when
the judges judged'', although the Syriac Christian tradition places it later, between Ecclesiastes and the Song of Songs. It is named after its central figure,
Ruth the Moabitess, the great - grandmother of David.
</item 44>

<item 45>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 45>

<item 46>
Abraham A. Haring House
Abraham A. Haring House is located in Rockleigh, Bergen County, New Jersey, United States. The house was built in 1758 and was added to the National Register of
Historic Places on January 10, 1983.
</item 46>

<item 47>
Rebecca
Rebecca appears in the Hebrew Bible as the wife of Isaac and the mother of Jacob and Esau. According to biblical tradition, Rebecca was the daughter of Bethuel
the Aramean from Paddan Aram, also called Aram - Naharaim, and sister of Laban the Aramean. She was the grand daughter of Milcah (Sarah's sister according to
Talmudic teachings) and Nahor (brother of Abraham). Rebecca and Isaac were one of the four couples that some believe are buried in the Cave of the Patriarchs,
the other three being Adam and Eve, Abraham and Sarah, and Jacob and Leah.
</item 47>

<item 48>
Atalia
The original Athaliah was a Biblical queen of Judea, whom the Bible presents as a tyrannical usurper and idolater. Used, though not commonly, as a female first
name in Israel, Atalia is a secularist name associated with the sector of Israeli society which tends to rebel against old traditions and conventions and seek
new ways. This meaning is obvious to Israeli audiences, and clearly has some relevance to the film's themes.
</item 48>

<item 49>
Abraham Shimonaya
Mar Abraham Shimonaya (or "Shem'onaya", circa 1862–1915) was a Bishop of the Assyrian Church of the East who converted to Catholicism in 1903 and joined the
Chaldean Catholic Church. Between 1903 and his death in 1915 he was bishop of the Chaldean diocese of Hakkari.
</item 49>

<item 50>
Kir Fard
Kir Fard was an Armenian Roupenian nobleman who held the fortress of Kalonoros, later known as Alanya, until 1221, when it was besieged by the Seljuq Sultan
Alaeddin Keykubad I. He surrendered his fortress in exchange for the fief of Akşehir, and gave his daughter Hunat Hatun in marriage to Kayqubad, who later
fathered Kaykhusraw II.
</item 50>
=== END ITEM id=4db1f306365f81e8 ===

=== ITEM id=519fbce07cf8555b ===
Gold sentences and facts:
Sentence 0: When the Winter War broke out the Finnish Navy moved to occupy the de-militarized Åland Islands and to protect merchant shipping. In the first month of the war, battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto. At Koivisto and Hanko, the batteries forced Soviet battleships to retire with damage. Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed. In December 1939 the ice became so thick that only the ice-breakers could still move. The two coastal defence ships were moved to the harbour in Turku where they were used to strengthen the air-defences of the city. They remained there for the rest of the war.
  Fact 0.0: When the Winter War broke out, the Finnish Navy moved to occupy the de-militarized Åland Islands.
  Fact 0.1: When the Winter War broke out, the Finnish Navy moved to protect merchant shipping.
  Fact 0.2: In the first month of the war, battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto.
  Fact 0.3: At Koivisto and Hanko, the batteries forced Soviet battleships to retire with damage.
  Fact 0.4: Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed.
  Fact 0.5: In December 1939 the ice became so thick that only the ice-breakers could still move.
  Fact 0.6: The two coastal defence ships were moved to the harbour in Turku.
  Fact 0.7: The two coastal defence ships were used to strengthen the air-defences of Turku.
  Fact 0.8: The two coastal defence ships remained in Turku for the rest of the war.
Sentence 1: The R-class patrol boats was a class of Finnish patrol boats, originally constructed as coastal minesweepers. They were modified into patrol boats by the end of the 1960s and transferred to the Patrol Flotilla and later to the 7th Missile Flotilla. They were then used for sea patrol and as anti-submarine warfare vessels. They were stricken from the Finnish Navy list in the 1990s. The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger and the vessels are therefore sometimes referred to as the Rihtniemi and "Ruissalo" classes. However, the Finnish Navy used the designation R class for all five vessels.
  Fact 1.0: The R-class patrol boats were a class of Finnish patrol boats, originally constructed as coastal minesweepers.
  Fact 1.1: The R-class boats were modified into patrol boats by the end of the 1960s.
  Fact 1.2: The R-class boats were transferred to the Patrol Flotilla and later to the 7th Missile Flotilla.
  Fact 1.3: The R-class boats were used for sea patrol and as anti-submarine warfare vessels.
  Fact 1.4: The R-class boats were stricken from the Finnish Navy list in the 1990s.
  Fact 1.5: The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger.
  Fact 1.6: The three later vessels are sometimes referred to as the Rihtniemi and "Ruissalo" classes.
  Fact 1.7: The Finnish Navy used the designation R class for all five vessels.

Retrieved items:
<item 1>
HMS Leeds Castle (P258)
HMS "Leeds Castle" (P258) was a Castle-class patrol ship built by Hall, Russell & Company of Aberdeen, Scotland for the Royal Navy. She was launched in October
1980 and commissioned the following August. She was involved in the 1982 Falklands War, operating between the British territories of Ascension Island, South
Georgia, and the Falkland Islands as a dispatch vessel commanded by Lieutenant-Commander Colin Hamilton.
</item 1>

<item 2>
Lake-class patrol vessel
The Lake-class patrol vessel was a class of patrol vessels built in 1974 for the Royal New Zealand Navy by the British boat builders Brooke Marine.
</item 2>

<item 3>
R-class patrol boat
The R-class patrol boats was a class of Finnish patrol boats, originally constructed as coastal minesweepers. They were modified into patrol boats by the end of
the 1960s and transferred to the Patrol Flotilla and later to the 7th Missile Flotilla. They were then used for sea patrol and as anti-submarine warfare
vessels. They were stricken from the Finnish Navy list in the 1990s. The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger and the
vessels are therefore sometimes referred to as the Rihtniemi and "Ruissalo" classes. However, the Finnish Navy used the designation R class for all five
vessels.
</item 3>

<item 4>
German submarine U-109 (1940)
The German submarine "U-109" was a Type IXB U-boat of Nazi Germany's "Kriegsmarine" that operated during World War II. She conducted nine war-patrols, sinking
12 ships and damaging one. All but one of these successes were during the six patrols she carried out under the command of the U-boat ace, Heinrich Bleichrodt.
</item 4>

<item 5>
Canadian Bird-class patrol vessel
The Bird-class patrol vessels were a class of patrol vessels operated by the Royal Canadian Navy (RCN) during the Cold War. The class derives its name from
large birds found in Canada and was designed by the RCN as a replacement for the remaining Second World War-era Fairmile motor launches used for coastal patrol.
</item 5>

<item 6>
PT boat
A PT boat (short for Patrol Torpedo boat) was a torpedo - armed fast attack craft used by the United States Navy in World War II. It was small, fast, and
inexpensive to build, valued for its maneuverability and speed but hampered at the beginning of the war by ineffective torpedoes, limited armament, and
comparatively fragile construction that limited some of the variants to coastal waters.
</item 6>

<item 7>
USS Dour (AM-223)
USS "Dour" (AM-223) was an built for the United States Navy during World War II. She was awarded three battle stars for service in the Pacific during World War
II. She was decommissioned in March 1947 and placed in reserve. While she remained in reserve, "Dour" was reclassified as MSF-223 in February 1955 but never
reactivated. In October 1962, she was sold to the Mexican Navy and renamed ARM "DM-16". She was stricken from Mexican Navy service in 1986, but her ultimate
fate is not reported in secondary sources.
</item 7>

<item 8>
John Kerry
During his tour on the guided missile frigate USS Gridley, Kerry requested duty in South Vietnam, listing as his first preference a position as the commander of
a Fast Patrol Craft (PCF), also known as a "Swift boat." These 50-foot (15 m) boats have aluminum hulls and have little or no armor, but are heavily armed and
rely on speed. "I didn't really want to get involved in the war", Kerry said in a book of Vietnam reminiscences published in 1986. "When I signed up for the
swift boats, they had very little to do with the war. They were engaged in coastal patrolling and that's what I thought I was going to be doing." However, his
second choice of billet was on a river patrol boat, or "PBR", which at the time was serving a more dangerous duty on the rivers of Vietnam.
</item 8>

<item 9>
USS Rhodes (DE-384)
USS "Rhodes" (DE-384) was an "Edsall"-class destroyer escort built for the United States Navy during World War II. She served in the Atlantic Ocean and the
Pacific Ocean and provided destroyer escort protection against submarine and air attack for Navy vessels and convoys. Post-war she served the Navy as a radar
picket ship.
</item 9>

<item 10>
HMAS Vendetta (D08)
HMAS "Vendetta" was one of three "Daring" class destroyers built for and operated by the Royal Australian Navy (RAN). The destroyer was built by Williamstown
Naval Dockyard and entered service in 1958. During her early career, "Vendetta" was deployed to the Far East Strategic Reserve on multiple occasions. In 1965
and 1966, the destroyer undertook deterrence patrols during the Indonesia-Malaysia Confrontation. Along with several runs escorting the troop transport to
Vietnam, from late 1969 to early 1970 "Vendetta" was assigned to combat operations, and became the only Australian-built warship to serve in a shore bombardment
role during the Vietnam War.
</item 10>
=== END ITEM id=519fbce07cf8555b ===
