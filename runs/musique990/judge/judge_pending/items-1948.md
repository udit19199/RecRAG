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

=== ITEM id=761b679292b1a043 ===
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
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 25 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (15 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 1>

<item 2>
Gerry Morielli
In 1978, Morielli signed with the Houston Hurricane of the North American Soccer League. He would play three seasons with the Hurricane. In the fall of 1978, he
began his indoor career with the Houston Summit of the Major Indoor Soccer League. The Summit drew most of its roster from the Hurricane. After two seasons with
the Summit, Morielli moved to the Baltimore Blast for one season before finishing his career with the Hartford Hellions.
</item 2>

<item 3>
David Bascome
David Bascome started his First Division soccer career at the age of 16 with North Village Rams in Bermuda. At 20 years of age, he signed his first professional
contract with the Harrisburg Heat of the National Professional Soccer League, USA. After 13 seasons of professional indoor soccer, Bascome won his first
Championship during his 2003–2004 campaign with the Baltimore Blast.
</item 3>

<item 4>
Manchester City F.C.
The club's most successful period was in the late 1960s and early 1970s, when they won the League Championship, FA Cup, League Cup and European Cup Winners' Cup
under the management team of Joe Mercer and Malcolm Allison. After losing the 1981 FA Cup Final, the club went through a period of decline, culminating in
relegation to the third tier of English football for the only time in their history in 1998. Having regained their Premier League status in the early 2000s, the
club was purchased in 2008 by Abu Dhabi United Group and has since become one of the wealthiest in the world. Since 2011, the club have won five major honours,
including the Premier League in 2012 and 2014.
</item 4>

<item 5>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 5>

<item 6>
Inter Club d'Escaldes
Inter Club d'Escaldes was founded in Escaldes-Engordany in 1991 and being founder member of Primera Divisió in 1995, the Premier League of Andorra. The club was
playing since then in the top flight until April 2015 when the team was relegated after finishing 8th in the regular league. The club returned in Primera
Divisió after two seasons, in May 2017.
</item 6>

<item 7>
Khasim Mirza
Born to an Indian father and a Filipina mother, Mirza played for the University of Santo Tomas Growling Tigers in the University Athletic Association of the
Philippines for three seasons (2007 to 2009). He then played for the Philippine Patriots in the Asean Basketball League from 2009 to 2010 before being drafted
16th overall in the second round of the 2010 PBA draft by PBA expansion team Meralco Bolts.
</item 7>

<item 8>
José Cancela
After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft, but dealt to the Colorado Rapids in April of the following year in
exchange for a Youth International slot to be held by Toronto until 2009. He was waived by the Rapids before the 2008 season.
</item 8>

<item 9>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 9>

<item 10>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 10>

<item 11>
Nestor Morales Stadium
Nestor Morales Stadium is a baseball stadium in Humacao, Puerto Rico. The stadium, located at the Osvaldo Gil Bosch sports complex, is also used for soccer by
the Grises de Humacao double A baseball team and the Tornados de Humacao who play in the Puerto Rico Soccer League.
</item 11>

<item 12>
José Quirante
He played for FC Barcelona and Real Madrid. When playing for Real, he did not give up his attachment to Barcelona. He was the first footballer to play for the
two rivals.
</item 12>

<item 13>
Montreal Impact
The Montreal Impact () is a Canadian professional soccer team based in Montreal, Quebec. The Impact competes as a member of the Eastern Conference in Major
League Soccer (MLS). The team began play in 2012 as an expansion team of the league, being the league's third Canadian club, and replaced the North American
Soccer League team of the same name.
</item 13>

<item 14>
Robson Moura
Moura is known for his innovative style and ever-evolving technique in the world of jiu-jitsu. He won his division in the BJJ Mundials from 1996 through 2000,
and again in 2007. He is recognized by the IBJJF, CBJJF & CBJJO. Having established and taught at academies in Brazil, he runs his Robson Moura Brazilian Jiu
Jitsu Academy at 11220 W. Hillsborough, Tampa, Florida.
</item 14>

<item 15>
David Beckham
By Christmas 2004, with the team sitting in second position in the league, García Remón was dismissed, and Vanderlei Luxemburgo became the new head coach.
However, the well-travelled Brazilian failed to inspire the team to the title as Real again finished the season in second position. On 3 December 2005, Beckham
was sent off for the third time that season in a league match against Getafe CF. A day later Luxemburgo was sacked and was replaced by Juan Ramón López Caro. By
the end of that season, Beckham led La Liga in number of assists.
</item 15>

<item 16>
Palau Tiger Team
Palau Tiger Team was a Palauan association football club which competed in the Palau Soccer League, the top level league in Palau, in 2006-07, when they
finished fourth losing 2-4 to Mount Everest Nepal in the third place play-off. Due to fragmentary records, it is not known how many other seasons they competed.
</item 16>

<item 17>
2014–15 Oman Professional League
The 2014-15 Oman Professional League (known as the "Omantel Professional League" for sponsorship reasons) was the 39th edition of the top football league in
Oman. The season began on 11 September 2014, and concluded on 28 May 2015. Al-Nahda Club were the defending champions, having won their third title in the
previous 2013–14 season. On Saturday, 9 May 2015, Al-Oruba SC were crowned the champions of the 2014–15 Oman Professional League with three games to spare after
Sur SC was held to a 2-2 draw by Al-Suwaiq Club at the Al-Seeb Stadium. Al-Oruba who had beaten Sohar SC, 1-0 on Friday took their tally to 48 points from 23
matches, gaining an unassailable lead of eight points ahead of second-placed Sur. Sur, which needed to win on Saturday to keep their title hopes alive, and
settled for one point to take its tally to 40 points, helping the fierce rivals from Sur city to win their 4th domestic title.
</item 17>

<item 18>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 18>

<item 19>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 19>

<item 20>
Southern Football League
For the 1979–80 season, thirteen Premier Division clubs joined the newly formed Alliance Premier League. The Premier Division and Division One were subsequently
merged, and two regional divisions formed.
</item 20>
=== END ITEM id=761b679292b1a043 ===

=== ITEM id=3ce1a8e61c6151ed ===
Gold sentences and facts:
Sentence 0: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 0.0: Alpena Power Company is a public utility company.
  Fact 0.1: Alpena Power Company provides electricity to most of Alpena County, Michigan.
  Fact 0.2: Alpena Power Company provides electricity to southeastern Presque Isle County.
  Fact 0.3: Alpena Power Company provides electricity to the village of Hillman, in Montmorency County.
  Fact 0.4: The headquarters of Alpena Power Company are located in Alpena, Michigan.
  Fact 0.5: Alpena Power Company was founded in 1881.
  Fact 0.6: Alpena Power Company was founded by George N. Fletcher.
Sentence 1: In 2013 tourism within the state from local citizens accounted for 39.9% of tourists, the second highest originating location for tourists to Tennessee is the state of Georgia, accounting for 8.4% of tourists.:17 Forty-four percent of stays in the state were "day trips", 25% stayed one night, 15% stayed two nights, and 11% stayed 4 or more nights. The average stay was 2.16 nights, compared to 2.03 nights for the US as a whole.:40 The average person spent $118 per day: 29% on transportation, 24% on food, 17% on accommodation, and 28% on shopping and entertainment.:44
  Fact 1.0: In 2013, tourism from local citizens accounted for 39.9% of tourists within Tennessee.
  Fact 1.1: In 2013, Georgia was the second highest originating location for tourists to Tennessee, accounting for 8.4% of tourists.
  Fact 1.2: Forty-four percent of stays in Tennessee were day trips.
  Fact 1.3: 25% of stays in Tennessee were one-night stays.
  Fact 1.4: 15% of stays in Tennessee were two-night stays.
  Fact 1.5: 11% of stays in Tennessee were four or more nights.
  Fact 1.6: The average stay in Tennessee was 2.16 nights.
  Fact 1.7: The average stay in the US as a whole was 2.03 nights.
  Fact 1.8: The average person spent $118 per day in Tennessee.
  Fact 1.9: 29% of per-day spending in Tennessee was on transportation.
  Fact 1.10: 24% of per-day spending in Tennessee was on food.
  Fact 1.11: 17% of per-day spending in Tennessee was on accommodation.
  Fact 1.12: 28% of per-day spending in Tennessee was on shopping and entertainment.
Sentence 2: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 2.0: Sno*Drift is a rally racing event.
  Fact 2.1: Sno*Drift is held annually in Montmorency County, Michigan.
  Fact 2.2: Sno*Drift has headquarters in Atlanta, Michigan.
  Fact 2.3: Sno*Drift is currently the first Rally America National Rally Championship event of the season.
  Fact 2.4: Sno*Drift is currently organized into three distinct rallies.
  Fact 2.5: The national championship event of Sno*Drift covers both days of rallying.
  Fact 2.6: Sno*Drift includes two regional rally events, each covering one of the two days.
  Fact 2.7: Competitors may be entered in any or all of the Sno*Drift events simultaneously.
Sentence 3: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 3.0: The largest municipality by population in Georgia is Atlanta, with 420,003 residents.
  Fact 3.1: The smallest municipality by population in Georgia is Edge Hill, with 24 residents.
  Fact 3.2: The largest municipality by land area in Georgia is Augusta, a consolidated city-county.
  Fact 3.3: Augusta spans 302.47 sq mi (783.4 km).
  Fact 3.4: Edge Hill is tied for the smallest municipality by land area in Georgia, at 0.18 sq mi (0.47 km).
  Fact 3.5: Santa Claus is tied for the smallest municipality by land area in Georgia, at 0.18 sq mi (0.47 km).

Retrieved items:
<item 1>
Tennessee
In 2013 tourism within the state from local citizens accounted for 39.9% of tourists, the second highest originating location for tourists to Tennessee is the
state of Georgia, accounting for 8.4% of tourists.:17 Forty-four percent of stays in the state were "day trips", 25% stayed one night, 15% stayed two nights,
and 11% stayed 4 or more nights. The average stay was 2.16 nights, compared to 2.03 nights for the US as a whole.:40 The average person spent $118 per day: 29%
on transportation, 24% on food, 17% on accommodation, and 28% on shopping and entertainment.:44
</item 1>

<item 2>
Cumberland River
Although the Cumberland River basin is predominantly rural, there are also some large cities on the river, including Nashville and Clarksville, both in
Tennessee. In addition, the river system has been extensively developed for flood control, with major dams impounding both the main stem and many of its
important tributaries.
</item 2>

<item 3>
Nashville metropolitan area
The Mid-State Nashville - Davidson -- Murfreesboro -- Franklin, TN, Metropolitan Statistical Area Country United States State (s) Tennessee Largest city
Nashville Other cities Murfreesboro, Franklin Area Total 7,484 sq mi (19,380 km) Highest elevation 2,092 ft (638 m) Lowest elevation 359 ft (109 m) Population
(2016 est.) Total 1,865,298 Rank 36th in the U.S. Density 240 / sq mi (106 / km)
</item 3>

<item 4>
Tennessee
The state of Tennessee is rooted in the Watauga Association, a 1772 frontier pact generally regarded as the first constitutional government west of the
Appalachians. What is now Tennessee was initially part of North Carolina, and later part of the Southwest Territory. Tennessee was admitted to the Union as the
16th state on June 1, 1796. Tennessee was the last state to leave the Union and join the Confederacy at the outbreak of the U.S. Civil War in 1861. Occupied by
Union forces from 1862, it was the first state to be readmitted to the Union at the end of the war.
</item 4>

<item 5>
Tennessee
Stretching west from the Blue Ridge for approximately 55 miles (89 km) is the Ridge and Valley region, in which numerous tributaries join to form the Tennessee
River in the Tennessee Valley. This area of Tennessee is covered by fertile valleys separated by wooded ridges, such as Bays Mountain and Clinch Mountain. The
western section of the Tennessee Valley, where the depressions become broader and the ridges become lower, is called the Great Valley. In this valley are
numerous towns and two of the region's three urban areas, Knoxville, the 3rd largest city in the state, and Chattanooga, the 4th largest city in the state. The
third urban area, the Tri-Cities, comprising Bristol, Johnson City, and Kingsport and their environs, is located to the northeast of Knoxville.
</item 5>

<item 6>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 6>

<item 7>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 7>

<item 8>
Tennessee
Tennessee was admitted to the Union on June 1, 1796 as the 16th state. It was the first state created from territory under the jurisdiction of the United States
federal government. Apart from the former Thirteen Colonies only Vermont and Kentucky predate Tennessee's statehood, and neither was ever a federal territory.
The state boundaries, according to the Constitution of the State of Tennessee, Article I, Section 31, stated that the beginning point for identifying the
boundary was the extreme height of the Stone Mountain, at the place where the line of Virginia intersects it, and basically ran the extreme heights of mountain
chains through the Appalachian Mountains separating North Carolina from Tennessee past the Indian towns of Cowee and Old Chota, thence along the main ridge of
the said mountain (Unicoi Mountain) to the southern boundary of the state; all the territory, lands and waters lying west of said line are included in the
boundaries and limits of the newly formed state of Tennessee. Part of the provision also stated that the limits and jurisdiction of the state would include
future land acquisition, referencing possible land trade with other states, or the acquisition of territory from west of the Mississippi River.
</item 8>

<item 9>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 9>

<item 10>
Colonial Heights, Tennessee
Colonial Heights is a census-designated place (CDP) in Sullivan County, Tennessee, United States. The population was 6,934 at the 2010 census. It is part of the
Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area –
commonly known as the "Tri-Cities" region.
</item 10>
=== END ITEM id=3ce1a8e61c6151ed ===

=== ITEM id=89eded00a4316a9a ===
Gold sentences and facts:
Sentence 0: In 1978, five childhood friends win their junior high school basketball championship. Afterwards, they celebrate at a rented lake house. The friends' coach, whom they nickname ``Buzzer ''(Blake Clark), encourages them to live their lives in a similar way to how they played the game. Thirty years later, Lenny (Adam Sandler) has become an ambitious Hollywood talent agent with his wife, fashion designer Roxanne (Salma Hayek), and his three children -- daughter Becky (Alexys Nicole Sanchez) and two sons Greg (Jake Goldberg) and Keith (Cameron Boyce). The boys act very spoiled in his vicinity, much to his annoyance. Eric (Kevin James) claims he is now a co-owner of a lawn furniture company, but is disappointed in his wife Sally (Maria Bello) for continuing to breastfeed Bean (Morgan Gingerich), one of his two children, the other being Donna (Ada - Nicole Sanger). Kurt (Chris Rock) is a stay - at - home father with two children, Andre and Charlotte (Nadji Jeter and China Anne McClain). His wife Deanne (Maya Rudolph), the primary breadwinner of the family, is pregnant with another child and shares the house with her mother (Ebony Jo - Ann). Rob (Rob Schneider), nicknamed Carrot, has been divorced three times and holds custody of his daughters Jasmine, Amber, and Bridget (Madison Riley, Jamie Chung, and Ashley Loren). His current wife, Gloria (Joyce Van Patten), is 30 years older than him. Marcus (David Spade) is a slacker and lothario. All five friends regularly harass each other in comedic fashion throughout the film: Lenny for being rich, Eric for being overweight, Kurt for being skinny and useless, Rob for his continuous use of the joke`` Maize!'' and for having a much older wife, and Marcus for being sexually juvenile.
  Fact 0.0: In 1978, five childhood friends win their junior high school basketball championship.
  Fact 0.1: Afterwards, the friends celebrate at a rented lake house.
  Fact 0.2: The friends' coach, nicknamed 'Buzzer', is played by Blake Clark.
  Fact 0.3: The coach encourages the friends to live their lives in a similar way to how they played the game.
  Fact 0.4: Thirty years later, Lenny (Adam Sandler) has become an ambitious Hollywood talent agent.
  Fact 0.5: Lenny has a wife, fashion designer Roxanne (Salma Hayek).
  Fact 0.6: Lenny has three children: daughter Becky (Alexys Nicole Sanchez) and two sons, Greg (Jake Goldberg) and Keith (Cameron Boyce).
  Fact 0.7: The boys act very spoiled in Lenny's vicinity, much to his annoyance.
  Fact 0.8: Eric (Kevin James) claims he is now a co-owner of a lawn furniture company.
  Fact 0.9: Eric is disappointed in his wife Sally (Maria Bello) for continuing to breastfeed Bean (Morgan Gingerich).
  Fact 0.10: Bean is one of Eric's two children; the other is Donna (Ada-Nicole Sanger).
  Fact 0.11: Kurt (Chris Rock) is a stay-at-home father with two children, Andre and Charlotte (Nadji Jeter and China Anne McClain).
  Fact 0.12: Kurt's wife Deanne (Maya Rudolph) is the primary breadwinner of the family.
  Fact 0.13: Deanne is pregnant with another child.
  Fact 0.14: Deanne shares the house with her mother (Ebony Jo-Ann).
  Fact 0.15: Rob (Rob Schneider), nicknamed Carrot, has been divorced three times.
  Fact 0.16: Rob holds custody of his daughters Jasmine, Amber, and Bridget (Madison Riley, Jamie Chung, and Ashley Loren).
  Fact 0.17: Rob's current wife Gloria (Joyce Van Patten) is 30 years older than him.
  Fact 0.18: Marcus (David Spade) is a slacker and lothario.
  Fact 0.19: All five friends regularly harass each other in comedic fashion throughout the film.
  Fact 0.20: Lenny is harassed for being rich.
  Fact 0.21: Eric is harassed for being overweight.
  Fact 0.22: Kurt is harassed for being skinny and useless.
  Fact 0.23: Rob is harassed for his continuous use of the joke 'Maize!' and for having a much older wife.
  Fact 0.24: Marcus is harassed for being sexually juvenile.
Sentence 1: Big Stan is a 2007 American prison comedy directed and produced by Rob Schneider, who also starred in the film. The film co-stars Jennifer Morrison, Scott Wilson and David Carradine. The film also features Henry Gibson in his final role. Although released in some markets during the fall of 2008, it was released straight to DVD in the U.S. on March 24, 2009. It debuted at number 17 on the DVD rental charts of March 23–30, 2009. On the radio show "Loveline", Schneider stated that this film will be an "anti-man-raping" film — referring to prison rape.
  Fact 1.0: Big Stan is a 2007 American prison comedy.
  Fact 1.1: Big Stan was directed and produced by Rob Schneider.
  Fact 1.2: Rob Schneider also starred in Big Stan.
  Fact 1.3: Big Stan co-stars Jennifer Morrison, Scott Wilson and David Carradine.
  Fact 1.4: Big Stan also features Henry Gibson in his final role.
  Fact 1.5: Big Stan was released in some markets during the fall of 2008.
  Fact 1.6: Big Stan was released straight to DVD in the U.S. on March 24, 2009.
  Fact 1.7: Big Stan debuted at number 17 on the DVD rental charts of March 23–30, 2009.
  Fact 1.8: On the radio show 'Loveline', Schneider stated that this film will be an 'anti-man-raping' film.
  Fact 1.9: Schneider's 'anti-man-raping' remark refers to prison rape.

Retrieved items:
<item 1>
Grown Ups (film)
His wife Deanne (Maya Rudolph), the primary breadwinner of the family, is pregnant with another child and shares the house with her mother (Ebony Jo - Ann). Rob
(Rob Schneider), nicknamed Carrot, has been divorced three times and holds custody of his daughters Jasmine, Amber, and Bridget (Madison Riley, Jamie Chung, and
Ashley Loren). His current wife, Gloria (Joyce Van Patten), is 30 years older than him. Marcus (David Spade) is a slacker and lothario. All five friends
regularly harass each other in comedic fashion throughout the film: Lenny for being rich, Eric for being overweight, Kurt for being skinny and useless, Rob for
his continuous use of the joke`` Maize!'' and for having a much older wife, and Marcus for being sexually juvenile.
</item 1>

<item 2>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 2>

<item 3>
Take Your Daughter to Work Day (The Office)
Michael Scott (Steve Carell) is frustrated that Take Your Daughter to Work Day will force him to tone down his office antics. Toby Flenderson (Paul Lieberstein)
and Stanley Hudson (Leslie David Baker) bring their daughters, Sasha (Delaney Ruth Farrell) and Melissa (Jazz Raycole) respectively, Kevin Malone (Brian
Baumgartner) brings his fiancée's daughter, Abby, and Meredith Palmer (Kate Flannery) brings her son, Jake (Spencer Daniels). Pam Beesly (Jenna Fischer) is
determined to befriend one child by the end of the day. She tries with Abby, who instead takes a liking to Jim. Pam watches, clearly endeared to Jim's way with
kids. Sasha walks into Michael's office and plays with his toys, and after his jokes she is quite fond of him. Melissa develops a crush on Ryan Howard (B.J.
Novak) and asks for his number, while Kelly Kapoor (Mindy Kaling) alerts Stanley that Ryan may be up to something.
</item 3>

<item 4>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 4>

<item 5>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 5>

<item 6>
Big Stan
Big Stan is a 2007 American prison comedy directed and produced by Rob Schneider, who also starred in the film. The film co-stars Jennifer Morrison, Scott
Wilson and David Carradine. The film also features Henry Gibson in his final role. Although released in some markets during the fall of 2008, it was released
straight to DVD in the U.S. on March 24, 2009. It debuted at number 17 on the DVD rental charts of March 23–30, 2009. On the radio show "Loveline", Schneider
stated that this film will be an "anti-man-raping" film — referring to prison rape.
</item 6>

<item 7>
Bad Moms
Amy Mitchell (Mila Kunis) is a married woman in the Chicago suburbs with two children, Jane (Oona Laurence) and Dylan (Emjay Anthony), who feels overworked and
overcommitted. She works as a sales rep for a ``hip ''coffee company, prepares healthful, hand - packed lunches for her children, does most of their homework,
goes to all of their extracurricular activities, and is active in her school's PTA, run by the domineering Gwendolyn James (Christina Applegate) and her
cronies, Stacy (Jada Pinkett Smith) and Vicky (Annie Mumolo). When she catches her husband Mike (David Walton) cheating on her with a camgirl, Amy kicks him out
and attempts to keep everything together.
</item 7>

<item 8>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 8>

<item 9>
Grown Ups (film)
In 1978, five childhood friends win their junior high school basketball championship. Afterwards, they celebrate at a rented lake house. The friends' coach,
whom they nickname ``Buzzer ''(Blake Clark), encourages them to live their lives in a similar way to how they played the game. Thirty years later, Lenny (Adam
Sandler) has become an ambitious Hollywood talent agent with his wife, fashion designer Roxanne (Salma Hayek), and his three children -- daughter Becky (Alexys
Nicole Sanchez) and two sons Greg (Jake Goldberg) and Keith (Cameron Boyce). The boys act very spoiled in his vicinity, much to his annoyance. Eric (Kevin
James) claims he is now a co-owner of a lawn furniture company, but is disappointed in his wife Sally (Maria Bello) for continuing to breastfeed Bean (Morgan
Gingerich), one of his two children, the other being Donna (Ada - Nicole Sanger). Kurt (Chris Rock) is a stay - at - home father with two children, Andre and
Charlotte (Nadji Jeter and China Anne McClain).
</item 9>

<item 10>
The Cleveland Show
Sanaa Lathan voices Donna Tubbs, the wife of Cleveland, stepmother of Cleveland Brown Jr., and mother of Roberta and Rallo Tubbs. In developing the character,
Lathan said that the producers ``wanted her to be educated, but to have some edge. ''Prior to voicing Donna, Lathan had only one other voice credit in a
relatively low - budget film entitled The Golden Blaze. In addition to the show, she also primarily worked as an actress in such films as Alien vs. Predator,
Love & Basketball and The Family That Preys.
</item 10>
=== END ITEM id=89eded00a4316a9a ===

=== ITEM id=6869dcb1ce4374cb ===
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
General William C. Westmoreland Bridge
The General William C. Westmoreland Bridge connects the city of North Charleston with the West Ashley area of Charleston in South Carolina. Composed of twin
spans, it carries two lanes of Interstate 526 in each direction across the Ashley River and the surrounding marshes. It is often referred to as simply the
"Westmoreland Bridge".
</item 1>

<item 2>
Congaree National Park
Congaree National Park is a American national park in central South Carolina. The park received its official designation in 2003 as the culmination of a
grassroots campaign that began in 1969. The park preserves the largest tract of old growth bottomland hardwood forest left in the United States. The lush trees
growing in its floodplain forest are some of the tallest in the eastern United States, forming one of the highest temperate deciduous forest canopies remaining
in the world. The Congaree River flows through the park. About are designated as a wilderness area.
</item 2>

<item 3>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 3>

<item 4>
List of capitals in the United States
Washington, D.C. is the current federal capital city of the United States, as it has been since 1800. Each U.S. state has its own capital city, as do many of
its Insular areas. Historically, most states have not changed their capital city since becoming a state, but the capital cities of their respective preceding
colonies, territories, kingdoms, and republics typically changed multiple times. There have also been other governments within the current borders of the United
States with their own capitals, such as the Republic of Texas, Native American nations, and other unrecognized governments.
</item 4>

<item 5>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 5>

<item 6>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 6>

<item 7>
Charleston, South Carolina
Charleston is the oldest and largest city in the U.S. state of South Carolina, the county seat of Charleston County, and the principal city in the Charleston --
North Charleston -- Summerville Metropolitan Statistical Area. The city lies just south of the geographical midpoint of South Carolina's coastline and is
located on Charleston Harbor, an inlet of the Atlantic Ocean formed by the confluence of the Ashley and Cooper rivers. Charleston had an estimated population of
134,385 in 2016. The estimated population of the Charleston metropolitan area, comprising Berkeley, Charleston, and Dorchester counties, was 761,155 residents
in 2016, the third - largest in the state and the 78th - largest metropolitan statistical area in the United States.
</item 7>

<item 8>
Forest Acres, South Carolina
Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South
Carolina, Metropolitan Statistical Area.
</item 8>

<item 9>
Military history of the United States
Sectional tensions had long existed between the states located north of the Mason–Dixon line and those south of it, primarily centered on the "peculiar
institution" of slavery and the ability of states to overrule the decisions of the national government. During the 1840s and 1850s, conflicts between the two
sides became progressively more violent. After the election of Abraham Lincoln in 1860 (who southerners thought would work to end slavery) states in the South
seceded from the United States, beginning with South Carolina in late 1860. On April 12, 1861, forces of the South (known as the Confederate States of America
or simply the Confederacy) opened fire on Fort Sumter, whose garrison was loyal to the Union.
</item 9>

<item 10>
Greenville County, South Carolina
Greenville County is a county located in the state of South Carolina, in the United States. As of the 2010 census, the population was 451,225, making it the
most populous county in the state. In 2017, the estimated population of the county was 506,837. Its county seat is Greenville. The county is also home to the
Greenville County School District, the largest school system in South Carolina. County government is headquartered at Greenville County Square.
</item 10>
=== END ITEM id=6869dcb1ce4374cb ===

=== ITEM id=2a011636159df657 ===
Gold sentences and facts:
Sentence 0: The Battle of New Orleans was a series of engagements fought between December 14, 1814 and January 18, 1815, constituting the last major battle of the War of 1812. American combatants, commanded by Major General Andrew Jackson, prevented a much larger British force, commanded by Admiral Alexander Cochrane and General Edward Pakenham, from seizing New Orleans and the vast territory the United States had acquired with the Louisiana Purchase.
  Fact 0.0: The Battle of New Orleans was a series of engagements fought between December 14, 1814 and January 18, 1815.
  Fact 0.1: The Battle of New Orleans was the last major battle of the War of 1812.
  Fact 0.2: American combatants, commanded by Major General Andrew Jackson, prevented a much larger British force from seizing New Orleans.
  Fact 0.3: The British force was commanded by Admiral Alexander Cochrane and General Edward Pakenham.
  Fact 0.4: The British force sought to seize New Orleans and the vast territory the United States had acquired with the Louisiana Purchase.
Sentence 1: The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
  Fact 1.0: The Mother-in-Law Lounge is a live music venue, pub and shrine in New Orleans, Louisiana.
  Fact 1.1: The Mother-in-Law Lounge is dedicated to the memory of rhythm and blues singer Ernie K-Doe.
  Fact 1.2: The Mother-in-Law Lounge is at the downtown river corner of Claiborne Avenue and Columbus Street.
  Fact 1.3: The Mother-in-Law Lounge is in the 7th Ward of New Orleans.
  Fact 1.4: The exterior of the Mother-in-Law Lounge building is decorated with colorful murals.
  Fact 1.5: The murals depict K-Doe and other prominent figures in New Orleans music.
  Fact 1.6: The murals especially depict people who collaborated with K-Doe.
Sentence 2: "Here Come the Girls" is a song written by Allen Toussaint and originally recorded by Ernie K-Doe and released in 1970. It failed to chart at that time.
  Fact 2.0: "Here Come the Girls" is a song written by Allen Toussaint.
  Fact 2.1: "Here Come the Girls" was originally recorded by Ernie K-Doe.
  Fact 2.2: "Here Come the Girls" was released in 1970.
  Fact 2.3: "Here Come the Girls" failed to chart at that time.

Retrieved items:
<item 1>
Cecil Noble
He was 23 years old, and an Acting Corporal in the 2nd Battalion, The Rifle Brigade (Prince Consort's Own), British Army during the First World War when the
following deed took place for which he was awarded the Victoria Cross.
</item 1>

<item 2>
Jack Thomas Counter
He was 19 years old, and a private in the 1st Battalion, The King's (Liverpool) Regiment, British Army during the First World War when the following deed took
place for which he was awarded the VC.
</item 2>

<item 3>
Henry Havelock
Major General Sir Henry Havelock KCB (5 April 1795 – 24 November 1857) was a British general who is particularly associated with India and his recapture of
Cawnpore during the Indian Rebellion of 1857 (First War of Independence, Sepoy Mutiny).
</item 3>

<item 4>
Great Britain
After the Anglo - Saxon period, Britain was used as a historical term only. Geoffrey of Monmouth in his pseudohistorical Historia Regum Britanniae (c. 1136)
refers to the island as Britannia major (``Greater Britain ''), to distinguish it from Britannia minor (`` Lesser Britain''), the continental region which
approximates to modern Brittany, which had been settled in the fifth and sixth centuries by migrants from Britain. The term Great Britain was first used
officially in 1474, in the instrument drawing up the proposal for a marriage between Cecily the daughter of Edward IV of England, and James the son of James III
of Scotland, which described it as ``this Nobill Isle, callit Gret Britanee ''. It was used again in 1604, when King James VI and I styled himself`` King of
Great Brittaine, France and Ireland''.
</item 4>

<item 5>
Since You Been Gone
Rainbow's cover version, released in 1979 with Graham Bonnet on lead vocals, was a Top 10 single in the United Kingdom and was named the 82nd best hard rock
song of all time by VH1. Rainbow's version was used in a 2009 T - Mobile advertisement filmed at Liverpool Street station in London, England.
</item 5>

<item 6>
Liam Garrigan
Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage
Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is
best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last
Knight.
</item 6>

<item 7>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 7>

<item 8>
Philip Maud
Brigadier General Philip Maud CMG, CBE (8 August 1870 – 28 February 1947) was an English officer of the British Army, who is most notable for setting the "Maud
Line", an imaginary border in Kenya, which set the original position of the disputed Ilemi Triangle. Maud is also celebrated in the field of rugby union playing
international rugby for England, and in the 1890/91 season became one of the original members of the Barbarians Football Club.
</item 8>

<item 9>
Dave Sharp
Dave Sharp (born 28 January 1959) is an English guitarist who co-founded, along with Mike Peters, the Welsh punk/new wave band The Alarm.
</item 9>

<item 10>
The Best of British £1 Notes
The Best of British £1 Notes is a compilation album and DVD by John Lydon showing his work not only with the Sex Pistols and Public Image Ltd (PiL) but also as
a solo artist and collaborator and features "The Rabbit Song", a new song from his as yet unreleased second solo album. It was released by EMI and Virgin
Records.
</item 10>

<item 11>
Arthur William Garnett
Arthur William Garnett (1829–1861) was an English military and civil engineer in India from the time of the Second Anglo-Sikh War until just after the Indian
Rebellion of 1857.
</item 11>

<item 12>
Royal Edinburgh Military Tattoo
The first public military tattoo in Edinburgh was entitled ``Something About a Soldier ''and took place at the Ross Bandstand, Princes Street Gardens, in 1949.
The first official Edinburgh Military Tattoo was held in 1950 with eight items in the programme. It drew some 6,000 spectators seated in simple bench and
scaffold structures around the north, south, and east sides of the Edinburgh Castle esplanade. In 1952, the capacity of the stands was increased to accommodate
a nightly audience of 7,700, allowing 160,000 to watch the multiple live performances.
</item 12>

<item 13>
Here Come the Girls (song)
"Here Come the Girls" is a song written by Allen Toussaint and originally recorded by Ernie K-Doe and released in 1970. It failed to chart at that time.
</item 13>

<item 14>
The Machine Gunners
The Machine Gunners is a children's historical novel by Robert Westall, published by Macmillan in 1975. Set in northeastern England shortly after the Battle of
Britain (February 1941), it features children who find a crashed German aircraft with a machine gun and ammunition; they build a fortress and capture and
imprison a German gunner. The author also wrote a play based on the book, and others have adapted it for television and radio. A sequel, "Fathom Five", set two
years later, was published in 1979.
</item 14>

<item 15>
Alan Green (politician)
Green was educated at Brighton College and the University of London. In 1935 he joined a Blackburn manufacturer as a manager, and became a company director and
a member of a firm of textile engineers. He volunteered for the British Army at the outbreak of World War II and was commissioned into the Royal Artillery in
1942, serving in the Middle East and attaining the rank of Major.
</item 15>

<item 16>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 16>

<item 17>
David Ferguson Hunter
Hunter was 26 years old, and a corporal in the 1/5th Battalion, The Highland Light Infantry, British Army during the First World War when the following deed
took place for which he was awarded the VC on 23 October 1918.
</item 17>

<item 18>
Dad's Army
The show's theme tune, ``Who do you think you are kidding, Mr Hitler? ''was Jimmy Perry's idea, intended as a gentle pastiche of wartime songs. It was the only
pastiche in the series, as the other music used was contemporary to the 1940s. Perry wrote the lyrics himself and composed the music with Derek Taverner. Perry
persuaded one of his childhood idols, wartime entertainer Bud Flanagan, to sing the theme for 100 guineas. Flanagan died less than a year after the recording.
At the time it was widely believed to be a wartime song.
</item 18>

<item 19>
John Bell (Scottish actor)
John Bell (born October 20, 1997) is a Scottish actor who played Bain in two installments of the Hobbit film series, Angus in Battleship, Helius in Wrath of the
Titans and as Toby Coleman in Tracy Beaker Returns.
</item 19>

<item 20>
Charles Goring, 2nd Earl of Norwich
Charles Goring, 2nd Earl of Norwich (1615 – 3 March 1671) was an English soldier and aristocrat, the second son of Sir George Goring. Like his father and
brother, he fought for the King in the English Civil War, being colonel of a regiment of horse at the Battle of Langport in 1645. After the death of his elder
brother, General Lord Goring in 1658, he was styled Lord Goring. He married Alice, relict of Thomas Baker esquire of Forest House (afterwards named Goring
House), in Leyton, Essex, the eldest daughter of Robert Leman of Brightwell, Suffolk in 1659, and inherited his father's estate and titles in 1663. The 2nd Earl
died without issue in 1671 and all his titles became extinct. His tomb is in the Parish Church of St Mary the Virgin, Leyton, then in the county of Essex.
</item 20>
=== END ITEM id=2a011636159df657 ===

=== ITEM id=f0dc8eb5b20aea82 ===
Gold sentences and facts:
Sentence 0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 0.0: The Nintendo Entertainment System is also abbreviated as NES.
  Fact 0.1: The Nintendo Entertainment System is an 8-bit home video game console.
  Fact 0.2: The Nintendo Entertainment System was developed and manufactured by Nintendo.
  Fact 0.3: The Nintendo Entertainment System was initially released in Japan as the Family Computer.
  Fact 0.4: The Family Computer's Japanese name is Famirī Konpyūta.
  Fact 0.5: The Family Computer is also known by the portmanteau abbreviation Famicom.
  Fact 0.6: The Famicom's Japanese name is Famikon.
  Fact 0.7: The Family Computer is abbreviated as FC.
  Fact 0.8: The Family Computer was released on July 15, 1983.
  Fact 0.9: The Nintendo Entertainment System was released in North America during 1985.
  Fact 0.10: The Nintendo Entertainment System was released in Europe during 1986.
  Fact 0.11: The Nintendo Entertainment System was released in Australia in 1987.
  Fact 0.12: In South Korea, the Nintendo Entertainment System was known as the Hyundai Comboy.
  Fact 0.13: The Hyundai Comboy's Korean name is Hyeondae Keomboi.
  Fact 0.14: In South Korea, the Hyundai Comboy was distributed by SK Hynix.
  Fact 0.15: SK Hynix was known as Hyundai Electronics at that time.
  Fact 0.16: The Nintendo Entertainment System was succeeded by the Super Nintendo Entertainment System.
Sentence 1: To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on 16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
  Fact 1.0: The Family Computer was popular in Japan.
  Fact 1.1: NEC Home Electronics launched the PC Engine in 1987 to compete with the Family Computer in Japan.
  Fact 1.2: Sega Enterprises followed suit with the Mega Drive in 1988.
  Fact 1.3: The PC Engine and the Mega Drive were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis, respectively.
  Fact 1.4: Both the PC Engine and the Mega Drive were built on 16-bit architectures.
  Fact 1.5: Both the PC Engine and the Mega Drive offered improved graphics and sound over the 8-bit NES.
  Fact 1.6: It took several years for Sega's system to become successful.
  Fact 1.7: Nintendo executives were in no rush to design a new system.
  Fact 1.8: Nintendo executives reconsidered designing a new system when they began to see their dominance in the market slipping.
Sentence 2: Sunman is an unreleased action video game developed by EIM and planned to be published by Sunsoft for the Nintendo Entertainment System in 1992. Despite being mostly complete, it was never commercially released.
  Fact 2.0: Sunman is an unreleased action video game.
  Fact 2.1: Sunman was developed by EIM.
  Fact 2.2: Sunman was planned to be published by Sunsoft for the Nintendo Entertainment System in 1992.
  Fact 2.3: Sunman was mostly complete.
  Fact 2.4: Sunman was never commercially released.

Retrieved items:
<item 1>
World Series Baseball (video game)
Sega Sports' World Series Baseball, or simply World Series Baseball, is a sports game developed by BlueSky Software and published by Sega for the Genesis/Mega
Drive and Game Gear. It is the first game in the series and was originally released in 1994. A version for the Sega 32X, "World Series Baseball starring Deion
Sanders", would follow in 1995.
</item 1>

<item 2>
Sunman (video game)
Sunman is an unreleased action video game developed by EIM and planned to be published by Sunsoft for the Nintendo Entertainment System in 1992. Despite being
mostly complete, it was never commercially released.
</item 2>

<item 3>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 3>

<item 4>
Chakan: The Forever Man
Chakan: The Forever Man is a Sega Mega Drive/Genesis and Game Gear video game published by Sega of America during December 8, 1992. The game featured an
uncommonly dark premise for the time of its release, which saw the home console market flooded with licensed platformers based on family-friendly media.
</item 4>

<item 5>
Nintendo Entertainment System
Nintendo's near monopoly on the home video game market left it with a degree of influence over the industry. Unlike Atari, which never actively courted
third-party developers (and even went to court in an attempt to force Activision to cease production of Atari 2600 games), Nintendo had anticipated and
encouraged the involvement of third-party software developers; strictly, however, on Nintendo's terms. Some of the Nintendo platform-control measures were
adopted by later console manufacturers such as Sega, Sony, and Microsoft, although not as stringent.
</item 5>

<item 6>
Little Samson
Little Samson, known in Japan as , is a 1992 action platformer video game developed by Takeru and published by Taito Corporation for the Nintendo Entertainment
System.
</item 6>

<item 7>
Sonic the Hedgehog (1991 video game)
Sonic the Hedgehog is a platform video game developed by Sonic Team and published by Sega for the Sega Genesis console. The game was first released in North
America in June 1991, and in PAL regions and Japan the following month. The game features an anthropomorphic hedgehog named Sonic in a quest to defeat Doctor
Robotnik, a scientist who has imprisoned animals in robots and stolen the magical Chaos Emeralds. Sonic the Hedgehog's gameplay involves collecting rings as a
form of health and a simple control scheme, with jumping and attacking controlled by a single button.
</item 7>

<item 8>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 8>

<item 9>
Sega Genesis
The Sega Genesis, known as the Mega Drive in regions outside of North America, is a 16 - bit home video game console developed and sold by Sega. The Genesis was
Sega's third console and the successor to the Master System. Sega released the console as the Mega Drive in Japan in 1988, followed by North America as the
Genesis in 1989. In 1990, the console was distributed as the Mega Drive by Virgin Mastertronic in Europe, Ozisoft in Australasia, and Tectoy in Brazil. In South
Korea, the systems were distributed by Samsung as the Super Gam * Boy and later the Super Aladdin Boy.
</item 9>

<item 10>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 10>
=== END ITEM id=f0dc8eb5b20aea82 ===
