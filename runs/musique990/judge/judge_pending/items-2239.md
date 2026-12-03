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

=== ITEM id=903e752923cd3260 ===
Gold sentences and facts:
Sentence 0: Between the 1992–93 season and the 2012–13 season, Premier League clubs had won the UEFA Champions League four times (as well as supplying five of the runners-up), behind Spain's La Liga with six wins, and Italy's Serie A with five wins, and ahead of, among others, Germany's Bundesliga with three wins (see table here). The FIFA Club World Cup (or the FIFA Club World Championship, as it was originally called) has been won by Premier league clubs once (Manchester United in 2008), and they have also been runners-up twice, behind Brazil's Brasileirão with four wins, and Spain's La Liga and Italy's Serie A with two wins each (see table here).
  Fact 0.0: Between the 1992–93 season and the 2012–13 season, Premier League clubs won the UEFA Champions League four times.
  Fact 0.1: Between the 1992–93 season and the 2012–13 season, Premier League clubs supplied five UEFA Champions League runners-up.
  Fact 0.2: Between the 1992–93 season and the 2012–13 season, Spain's La Liga won the UEFA Champions League six times, more than Premier League clubs.
  Fact 0.3: Between the 1992–93 season and the 2012–13 season, Italy's Serie A won the UEFA Champions League five times.
  Fact 0.4: Between the 1992–93 season and the 2012–13 season, Germany's Bundesliga won the UEFA Champions League three times.
  Fact 0.5: Between the 1992–93 season and the 2012–13 season, Premier League clubs had more UEFA Champions League wins than Germany's Bundesliga.
Sentence 1: The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
  Fact 1.0: The FIFA Club World Cup, also called the FIFA Club World Championship as it was originally called, has been won by Premier League clubs once.
  Fact 1.1: The only FIFA Club World Cup won by Premier League clubs was won by Manchester United in 2008.
  Fact 1.2: Premier League clubs have been runners-up in the FIFA Club World Cup twice.
  Fact 1.3: Brazil's Brasileirão has four FIFA Club World Cup wins, more than the Premier League clubs' two runners-up finishes.
  Fact 1.4: Spain's La Liga has two FIFA Club World Cup wins.
  Fact 1.5: Italy's Serie A has two FIFA Club World Cup wins.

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
List of UEFA club competition winners
Real Madrid hold the record for the most overall titles, with 22 followed by Milan's 17 titles. Spanish teams hold the record for the most wins in each of the
three main UEFA club competitions: Real Madrid, with thirteen European Cup / UEFA Champions League titles; Sevilla, with five UEFA Cup / UEFA Europa League
titles; and Barcelona, with four Cup Winners' Cup titles. Milan share the most Super Cup wins (five) with Barcelona, and the most Intercontinental Cup wins
(three) with Real Madrid. German clubs Hamburg, Schalke 04 and Stuttgart, and Spanish club Villarreal are the record holders by titles won in the UEFA Intertoto
Cup (twice each).
</item 2>

<item 3>
El Clásico
The rivalry reflected in El Clásico matches comes about as Real Madrid and Barcelona are the most successful football clubs in Spain. As seen below, Barcelona
leads Real Madrid 94 -- 91 in terms of official overall trophies. While the Inter-Cities Fairs Cup is recognised as the predecessor to the UEFA Cup, it was not
organised by UEFA. Consequently, UEFA does not consider clubs' records in the Fairs Cup to be part of their European record. However, FIFA does view the
competition as a major honour.
</item 3>

<item 4>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 4>

<item 5>
FC Barcelona
In the 2005–06 season, Barcelona repeated their league and Supercup successes. The pinnacle of the league season arrived at the Santiago Bernabéu Stadium in a
3–0 win over Real Madrid. It was Frank Rijkaard's second victory at the Bernabéu, making him the first Barcelona manager to win there twice. Ronaldinho's
performance was so impressive that after his second goal, which was Barcelona's third, some Real Madrid fans gave him a standing ovation. In the Champions
League, Barcelona beat the English club Arsenal in the final. Trailing 1–0 to a 10-man Arsenal and with less than 15 minutes remaining, they came back to win
2–1, with substitute Henrik Larsson, in his final appearance for the club, setting up goals for Samuel Eto'o and fellow substitute Juliano Belletti, for the
club's first European Cup victory in 14 years.
</item 5>

<item 6>
Premier League records and statistics
Most points in a season: 95, Chelsea (2004 -- 05) Fewest points in a season: 11, Derby County (2007 -- 08) Most points in a season without winning the league:
89, Manchester United (2011 -- 12) Fewest points in a season while winning the league: 75, Manchester United (1996 -- 97) Most points in a season while being
relegated: 42 games: 49, Crystal Palace (1992 -- 93) 38 games: 42, West Ham United (2002 -- 03) Fewest points in a season while surviving relegation: 34, West
Bromwich Albion (2004 -- 05)
</item 6>

<item 7>
2012–13 Premier League
The 2012–13 Premier League (known as the Barclays Premier League for sponsorship reasons) was the 21st season of the Premier League, the English professional
league for association football clubs, since its establishment in 1992. The fixture schedule was released on 18 June 2012. The season began on 18 August 2012
and ended on 19 May 2013.
</item 7>

<item 8>
Premier League
Between the 1992–93 season and the 2012–13 season, Premier League clubs had won the UEFA Champions League four times (as well as supplying five of the
runners-up), behind Spain's La Liga with six wins, and Italy's Serie A with five wins, and ahead of, among others, Germany's Bundesliga with three wins (see
table here). The FIFA Club World Cup (or the FIFA Club World Championship, as it was originally called) has been won by Premier league clubs once (Manchester
United in 2008), and they have also been runners-up twice, behind Brazil's Brasileirão with four wins, and Spain's La Liga and Italy's Serie A with two wins
each (see table here).
</item 8>

<item 9>
FC Barcelona
Barcelona won the treble in the 2014–2015 season, winning La Liga, Copa del Rey and UEFA Champions League titles, and became the first European team to have won
the treble twice. On 17 May, the club clinched their 23rd La Liga title after defeating Atlético Madrid. This was Barcelona's seventh La Liga title in the last
ten years. On 30 May, the club defeated Athletic Bilbao in the Copa del Rey final at Camp Nou. On 6 June, Barcelona won the UEFA Champions League final with a
3–1 win against Juventus, which completed the treble, the club's second in 6 years. Barcelona's attacking trio of Messi, Suárez and Neymar, dubbed MSN, scored
122 goals in all competitions, the most in a season for an attacking trio in Spanish football history.
</item 9>

<item 10>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 10>
=== END ITEM id=903e752923cd3260 ===

=== ITEM id=0bc167f927625209 ===
Gold sentences and facts:
Sentence 0: Fair Oaks is bounded on the south side by the American River, and Rancho Cordova, on the north side by the city of Citrus Heights, on the west side by Carmichael, and the east side by Orangevale and Folsom. Fair Oaks has a mix of suburban and semi-rural neighborhoods.
  Fact 0.0: Fair Oaks is bounded on the south side by the American River and Rancho Cordova.
  Fact 0.1: Fair Oaks is bounded on the north side by the city of Citrus Heights.
  Fact 0.2: Fair Oaks is bounded on the west side by Carmichael.
  Fact 0.3: Fair Oaks is bounded on the east side by Orangevale and Folsom.
  Fact 0.4: Fair Oaks has a mix of suburban and semi-rural neighborhoods.
Sentence 1: Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18, 2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
  Fact 1.0: Bella Vista High School is a public high school in Fair Oaks, California.
  Fact 1.1: Bella Vista High School is a member of the San Juan Unified School District.
  Fact 1.2: In 2003, the California Department of Education's School Recognition Program honored Bella Vista High School as a 'California Distinguished School'.
  Fact 1.3: Bella Vista High School was the only school in Sacramento County to receive this honor in 2003.
  Fact 1.4: In 2009, Bella Vista High School received the same recognition again from the California Department of Education.
  Fact 1.5: On November 18, 2010, Bella Vista High School celebrated its 50th anniversary with a special presentation for all past and current students.
  Fact 1.6: The 50th anniversary presentation included a guided tour of the school spotlighting where changes have been made throughout the campus.
  Fact 1.7: Bella Vista High School was founded in 1960.

Retrieved items:
<item 1>
Buena Vista High School (Texas)
Buena Vista High School or Buena Vista School is a public high school located in Imperial, Texas (USA) and classified as a 1A school by the UIL. It is part of
the Buena Vista Independent School District located in extreme north central Pecos County. In 2015, the school was rated "Met Standard" by the Texas Education
Agency.
</item 1>

<item 2>
East Ridge High School (Minnesota)
East Ridge High School is one of two public high schools located in Woodbury, Minnesota, United States, the other being Woodbury High School. It is operated by
South Washington County Schools.
</item 2>

<item 3>
Oak Lawn, Illinois
Oak Lawn is a suburb of Chicago, located southwest of the city. It shares borders with the city in two areas, but is surrounded mostly by other suburbs.
</item 3>

<item 4>
Bella Vista High School
Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California
Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in
Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18,
2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the
school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
</item 4>

<item 5>
Firvale
Firvale is a community in the Bella Coola Valley of the Central Coast region of British Columbia, Canada, located at the confluence of Burnt Bridge Creek and
the Bella Coola River, northeast of the valley's main community of Bella Coola.
</item 5>

<item 6>
Sierra Linda High School
Sierra Linda High School is a high school located in the west part of Phoenix, Arizona, USA, administered by the Tolleson Union High School District. It had
1,787 students as of October 1, 2013. It opened in 2008; due to facility issues, students attended the first semester of classes at La Joya Community High
School, then moved into the campus in January 2009. Students of the 2012 cohort were the first graduating class, with approximately 355 students.
</item 6>

<item 7>
Bowie Independent School District
The Bowie Independent School District is a public school district based in Bowie, Texas (USA). Located in Montague County, the district also serves the city of
Sunset. Small portions of the district extend into Jack and Clay counties.
</item 7>

<item 8>
Rio Linda High School
Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified
School District, and was formerly part of the Grant Unified School District.
</item 8>

<item 9>
Del Campo High School
Del Campo High School Location Fair Oaks, California Information Type Public high school Established 1963 School district San Juan Unified School District
Principal Josh Gumacal Grades 9 to 12 Enrollment 1,803 (2014 - 15) Campus Suburban Color (s) Blue & Gold Team name Cougars Rivals Casa Roble High School, Bella
Vista High School Newspaper Roar Website Del Campo High School Online
</item 9>

<item 10>
Fair Oaks, California
Fair Oaks is bounded on the south side by the American River, and Rancho Cordova, on the north side by the city of Citrus Heights, on the west side by
Carmichael, and the east side by Orangevale and Folsom. Fair Oaks has a mix of suburban and semi-rural neighborhoods.
</item 10>
=== END ITEM id=0bc167f927625209 ===

=== ITEM id=7e63596b4b4cc743 ===
Gold sentences and facts:
Sentence 0: The United States Naval Institute (USNI), based in Annapolis, Maryland, is a private, non-profit, professional military association that seeks to offer independent, nonpartisan forums for debate of national defense and security issues. In addition to publishing magazines and books, the Naval Institute holds several annual conferences.
  Fact 0.0: The United States Naval Institute (USNI) is based in Annapolis, Maryland.
  Fact 0.1: The USNI is a private, non-profit, professional military association.
  Fact 0.2: The USNI seeks to offer independent, nonpartisan forums for debate of national defense and security issues.
  Fact 0.3: The Naval Institute publishes magazines and books.
  Fact 0.4: The Naval Institute holds several annual conferences.
Sentence 1: In the Shadow of Greatness is a 2012 book written by 33 members of the United States Naval Academy Class of 2002 and published by the United States Naval Institute. The authors describe how their lives were shaped by their experiences at the Academy, the September 11 attacks, and events following graduation.
  Fact 1.0: In the Shadow of Greatness is a 2012 book.
  Fact 1.1: In the Shadow of Greatness was written by 33 members of the United States Naval Academy Class of 2002.
  Fact 1.2: In the Shadow of Greatness was published by the United States Naval Institute.
  Fact 1.3: The authors of In the Shadow of Greatness describe how their lives were shaped by their experiences at the Academy.
  Fact 1.4: The authors of In the Shadow of Greatness describe how their lives were shaped by the September 11 attacks.
  Fact 1.5: The authors of In the Shadow of Greatness describe how their lives were shaped by events following graduation.

Retrieved items:
<item 1>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 1>

<item 2>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 2>

<item 3>
Bioscience Horizons
Bioscience Horizons is an online scientific journal which publishes bioscience research. The journal has two aims: a) to publish high-quality research from
students, both undergraduate and Masters. b) to enable student authors to directly experience the process of academic publication, as corresponding authors. In
2014, the journal went international, attracting high-quality manuscript submissions from all over the world. Academic reviewers, who are experts in their
fields, assess manuscripts as rigorously as they would for other journals. "Bioscience Horizons" is published by a consortium of UK universities in partnership
with Oxford University Press and was established in 2008.
</item 3>

<item 4>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 4>

<item 5>
Bruce Chadwick
Bruce Chadwick spent 23 years as a journalist with the New York Daily News before earning a doctorate in American history in 1994 at Rutgers University, where
he now teaches part-time. Bruce Chadwick is also known as the world’s greatest professor.
</item 5>

<item 6>
Rajyasamacharam
Rajyasamacharam Editor Dr. Herman Gundert First issue June 1847 Final issue December 1850 Company Basal Evangelical Mission society (BMS) Country India Based in
Illikkunnu
</item 6>

<item 7>
Weird Shadows Over Innsmouth
Weird Shadows Over Innsmouth is an anthology of Cthulhu Mythos stories edited by Stephen Jones. It was published by Fedogan & Bremer in 2005 in an edition of
2,100 copies of which 100 were signed. The anthology contains a discarded draft of the H. P. Lovecraft novella "The Shadow Over Innsmouth" and several stories
by other authors written as sequels to the Lovecraft story. Eight of the stories are original to this collection. Others first appeared in the magazines "The
Acolyte" and "The Spook" or in anthologies.
</item 7>

<item 8>
Florence Meyer
She was born in New York City, the eldest daughter of Eugene Meyer (1875–1959), future publisher of the Washington Post, and Agnes Elizabeth (Ernst) Meyer
(1887–1970). Her younger sister was the future Washington Post publisher Katharine Graham. Her father was Jewish and her mother was Lutheran, from a family of
German descent. Along with her four siblings, she was baptized as a Lutheran but attended an Episcopal church.
</item 8>

<item 9>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 9>

<item 10>
Northern Journal
The Northern Journal is a weekly newspaper based out of Fort Smith, Northwest Territories, Canada. As of 2013, the "Northern Journal" provides coverage of
events in the Northwest Territories, alongside "NWT News/North". It also covers the Municipality of Wood Buffalo in northeastern Alberta, including Fort
Chipewyan, Fort McMurray and the oilsands industry. Up until January 2011, the "Northern Journal" was operated as the "Slave River Journal", until owner Don
Jaque made the decision to extend the scope of his publication to include the entirety of the Northwest Territories. The "Northern Journal" had a stated
circulation of 4,000, as of June 2013. In addition to resident journalists, "Northern Journal" draws from a number of freelance writers and photographers across
the NWT including regular contributors in Yellowknife.
</item 10>

<item 11>
Great Wolf Resorts
Black Wolf Lodge was founded in 1997 by brothers Jack and Andrew ``Turk ''Waterman, the original owners of Noah's Ark water park in Wisconsin Dells, Wisconsin.
Black Wolf Lodge was purchased by The Great Lakes Company in 1999. Later that year, founders Marc Vaccaro and Bruce Neviaser changed the name to Great Wolf
Lodge and the company headquarters were established in Madison, Wisconsin. In 2001, the company built a second location in Sandusky, Ohio, and named it Great
Bear Lodge. When a third location opened in 2003, the decision was made to place all future parks under the Great Wolf Lodge banner. The name of the Ohio
location was changed to Great Wolf Lodge in 2004. The chain has since added twelve additional locations and has one in development.
</item 11>

<item 12>
Marvel Comics
A series of new editors-in-chief oversaw the company during another slow time for the industry. Once again, Marvel attempted to diversify, and with the updating
of the Comics Code achieved moderate to strong success with titles themed to horror (The Tomb of Dracula), martial arts, (Shang-Chi: Master of Kung Fu),
sword-and-sorcery (Conan the Barbarian, Red Sonja), satire (Howard the Duck) and science fiction (2001: A Space Odyssey, "Killraven" in Amazing Adventures,
Battlestar Galactica, Star Trek, and, late in the decade, the long-running Star Wars series). Some of these were published in larger-format black and white
magazines, under its Curtis Magazines imprint. Marvel was able to capitalize on its successful superhero comics of the previous decade by acquiring a new
newsstand distributor and greatly expanding its comics line. Marvel pulled ahead of rival DC Comics in 1972, during a time when the price and format of the
standard newsstand comic were in flux.
</item 12>

<item 13>
H.I.V.E. (series)
Higher Institute of Villainous Education (2006) The Overlord Protocol (2007) Escape Velocity (2008) Interception Point / Spook's Tale (2009) (World Book day
Special, only 60 pages long and accompanied with other book) Dreadnought (2009) Rogue (2010) Zero Hour (2012) Aftershock (2014) Deadlock (2015)
</item 13>

<item 14>
Lord of the Nutcracker Men
Lord of the Nutcracker Men is a novel by Canadian author Iain Lawrence that takes place in England during the first year of World War I. The book was first
published in October 2001 by the Delacorte Press, and it was later reprinted in May 2003 by Dell-Laurel Leaf, an imprint of a division of Random House, Inc. The
book has become a bestseller, and is included in the required reading lists of many American high schools.
</item 14>

<item 15>
The Goblin Emperor
The Goblin Emperor is a 2014 fantasy novel written by the American author Sarah Monette under the pseudonym Katherine Addison. The novel received the Locus
Award for Best Fantasy Novel and was nominated for the Nebula, Hugo and World Fantasy Awards. It was well received by critics, who noted the strength of the
protagonist's characterization and, unusual for fantasy, the work's warm and understated tone.
</item 15>

<item 16>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 16>

<item 17>
Boston
Various LGBT publications serve the city's large LGBT (lesbian, gay, bisexual and transgender) community such as The Rainbow Times, the only minority and
lesbian-owned LGBT newsmagazine. Founded in 2006, The Rainbow Times is now based out of Boston, but serves all of New England.
</item 17>

<item 18>
The Shadow of Saganami
The Shadow of Saganami is a science fiction novel by American writer David Weber, published in 2004. Set in the Honorverse, it has been billed as the first in
the "Saganami Island" series, spun off from the main Honor Harrington series. The book debuted at #16 on "The New York Times" best seller list for hardcover
fiction.
</item 18>

<item 19>
Empire (comics)
Empire is an American comic book limited series created by Mark Waid and Barry Kitson. It has been published by Gorilla Comics (an Image Comics imprint), DC
Comics, and a partnership between Thrillbent and IDW Publishing.
</item 19>

<item 20>
James A. Farley Building
The James A. Farley Building is the main United States Postal Service building in New York City. It is located in Midtown Manhattan and was built along with the
original Pennsylvania Station in 1912. The building is famous for bearing the United States Postal Service creed: "Neither snow nor rain nor heat nor gloom of
night stays these couriers from the swift completion of their appointed rounds."
</item 20>

<item 21>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 21>

<item 22>
The Shadowers
The Shadowers is a novel by Donald Hamilton first published in 1964, continuing the exploits of assassin Matt Helm. It was the seventh novel of the series.
</item 22>

<item 23>
Jean-François Miniac
Jean-François Miniac (born 1967), better known under his pen name Solidor, is a French comic book creator (writer and artist). He was born in Paris born,
February 17, 1967, and lives in France.
</item 23>

<item 24>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 24>

<item 25>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 25>

<item 26>
Hicky's Bengal Gazette
Hicky's Bengal Gazette or the Original Calcutta General Advertiser was an English language weekly newspaper published in Kolkata (then Calcutta), the capital of
British India. It was the first newspaper printed in Asia, and was published for two years, before the East India Company seized the newspaper's types and
printing press. Founded by James Augustus Hicky, a highly eccentric Irishman who had previously spent two years in jail for debt, the newspaper was a strong
critic of the administration of the Governor General Warren Hastings. The newspaper was important for its provocative journalism well before its time and its
fight for free expression in India.
</item 26>

<item 27>
Lord Loss
Lord Loss is the first novel in the "Demonata" series written by best-selling teenage horror author Darren Shan. It was originally published in the UK on 6 June
2005. Soon after, it appeared in Japan and America, where Shan's previous series, The Saga of Darren Shan, had sold millions. The novel is set in Ireland and is
told in present tense first person through Grubbs Grady, a child whose family are all chess players.
</item 27>

<item 28>
Mark Schultz (comics)
Mark Schultz (; born June 7, 1955) is an American writer and illustrator of books and comics. His most widely recognized work is his self-created and owned
comic book series, "Xenozoic Tales," about a post-apocalyptic world where dinosaurs and other prehistoric creatures coexist with humans. He is also the current
writer of the "Prince Valiant" comic strip.
</item 28>

<item 29>
Fox Sports West and Prime Ticket
Fox Sports West and Prime Ticket are American regional sports networks owned by The Walt Disney Company, and operate as Fox Sports Networks affiliates. The
channels broadcast regional coverage of professional and collegiate sports events in California, focusing primarily on professional sports teams based in the
Greater Los Angeles area. Fox Sports West and Prime Ticket maintain general offices and studios based at the Staples Center in Downtown Los Angeles.
</item 29>

<item 30>
Richmond, Virginia
The Richmond Times-Dispatch, the local daily newspaper in Richmond with a Sunday circulation of 120,000, is owned by BH Media, a subsidiary of Warren Buffett's
Berkshire Hathaway company. Style Weekly is a standard weekly publication covering popular culture, arts, and entertainment, owned by Landmark Communications.
RVA Magazine is the city's only independent art music and culture publication, was once monthly, but is now issued quarterly. The Richmond Free Press and the
Voice cover the news from an African-American perspective.
</item 30>

<item 31>
L.E.G.I.O.N.
L.E.G.I.O.N. is a science fiction comic book created by Keith Giffen, Bill Mantlo and Todd McFarlane and published by DC Comics. The principal subject of the
comic book is a team of fictional extraterrestrial superheroes. The characters first appeared in "Invasion!" #1 (December 1988). The original series chronicled
the formation and activity of an interplanetary police force whose mission was to act as a peace-keeping force in their galaxy.
</item 31>

<item 32>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 32>

<item 33>
Too Big to Fail (book)
Too Big to Fail: The Inside Story of How Wall Street and Washington Fought to Save the Financial System—and Themselves, also known as Too Big to Fail: Inside
the Battle to Save Wall Street, is a non-fiction book by Andrew Ross Sorkin chronicling the events of the 2008 financial crisis and the collapse of Lehman
Brothers from the point of view of Wall Street CEOs and US government regulators. The book was released on October 20, 2009 by Viking Press.
</item 33>

<item 34>
Eleanor Greatorex
Eleanor Greatorex was born in 1854 in New York City. Her mother was Eliza Pratt Greatorex and her sister, Kathleen Greatorex.
</item 34>

<item 35>
The Times
The Times, along with the British Film Institute, sponsors the "The Times" bfi London Film Festival. It also sponsors the Cheltenham Literature Festival and the
Asia House Festival of Asian Literature at Asia House, London.
</item 35>

<item 36>
Texar's Revenge, or, North Against South
Texar's Revenge, or, North Against South () is the full title of the English translation of the novel written by the French science-fiction author Jules Verne,
and centers on the story of James Burbank, an antislavery northerner living near Jacksonville, Florida, and Texar, a pro-slavery southerner who holds a vendetta
against Burbank. Originally published in France in 1887, the book received a tepid reaction upon its release in the United States, partly because of Verne's
inexpertise regarding some details of the American Civil War, and has since fallen into obscurity compared to many of Verne's other works.
</item 36>

<item 37>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 37>

<item 38>
Timothy Gallwey
W. Timothy Gallwey (born 1938 in San Francisco) is an author who has written a series of books in which he has set forth a new methodology for coaching and for
the development of personal and professional excellence in a variety of fields that he calls "the Inner Game". Since he began writing in the 1970s, his books
include "The Inner Game of Tennis", "The Inner Game of Golf", "The Inner Game of Music" (with Barry Green), "Inner Skiing" and "The Inner Game of Work".
Gallwey's seminal work is "The Inner Game of Tennis", with more than one million copies in print. Besides sports, his training methods have been applied to the
fields of business, health, and education.
</item 38>

<item 39>
The Monterey County Herald
In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization
plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
</item 39>

<item 40>
Victor Heck
Victor Heck (born David Nordhaus, July 20, 1967 in St. Louis, Missouri) is an American editor and horror fiction author whose novels and short stories are
published under his pen name. He is the former owner/operator of DarkTales Publications. In 1999, Heck’s "The Asylum Volume 1: The Psycho Ward" was nominated
for the British Fantasy Award for Best Anthology.
</item 40>

<item 41>
Scorpion Swamp
Scorpion Swamp is a single-player adventuring gamebook written by Steve Jackson (the American game designer, as opposed to the series co-creator), illustrated
by Duncan Smith and originally published in 1984 by Puffin Books. It forms part of Steve Jackson and Ian Livingstone's "Fighting Fantasy" series. It is the 8th
in the series in the original Puffin series (). It was the first "Fighting Fantasy" book to be written by an author other than the co-creators of the series.
</item 41>

<item 42>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 42>

<item 43>
Jules Witcover
Witcover was born in Union City, New Jersey. Witcover began working in Washington for Newhouse Newspapers in 1954. He was reportedly steps away from where
Robert F. Kennedy was shot in 1968. He was also one of the reporters featured in the 1972 book on campaign journalism, "The Boys on the Bus", and eventually
came to be seen as a "journalistic institution," according to media critic Howard Kurtz.
</item 43>

<item 44>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 44>

<item 45>
The Shelbourne Ultimatum
The Shelbourne Ultimatum is a 2012 novel by Irish journalist and author Paul Howard and the twelfth in the Ross O'Carroll-Kelly series.
</item 45>

<item 46>
Vancouver Courier
The Vancouver Courier is a Canadian semiweekly local newspaper published in Vancouver, British Columbia, by the Van-Net chain owned by Glacier Media Group.
Currently, it is Canada's largest distributed community newspaper, with a weekly distribution of 265,000. The circulation estimate includes The "Vancouver
Courier", The "Vancouver Courier Downtown", and the "Vancouver Courier Westside", and The "Vancouver Courier Eastside" on Wednesdays.
</item 46>

<item 47>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 47>

<item 48>
Zena Tsarfin
Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College. While attending college, she entered the publishing industry
at 19 as an intern for the magazine "High Times". She later returned to "High Times", serving as the magazine's managing editor until 2001 and then again from
March 2006 to January 2007. From 2014–2016, Tsarfin was"High Times"' director of digital media.
</item 48>

<item 49>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 49>

<item 50>
Harare North
After a decade of emigration, Zimbabweans now refer to London as Harare North. The novel being political, the title alludes to
</item 50>

<item 51>
Joan Shorenstein
In 1985 Joan Shorenstein died of breast cancer and the following year, her parents donated $5 million to Harvard University to establish what is now known as
the Shorenstein Center on Media, Politics and Public Policy. It is currently run by the former Senior Vice President and Deputy Publisher of the "Los Angeles
Times," Nicco Mele.
</item 51>

<item 52>
The Times
On 26 July 2012, to coincide with the official start of the London 2012 Olympics and the issuing of a series of souvenir front covers, The Times added the
suffix "of London" to its masthead.
</item 52>

<item 53>
The Sun (United Kingdom)
Murdoch has responded to some of the arguments against the newspaper by saying that critics are "snobs" who want to "impose their tastes on everyone else",
while MacKenzie claims the same critics are people who, if they ever had a "popular idea", would have to "go and lie down in a dark room for half an hour". Both
have pointed to the huge commercial success of the Sun in this period and its establishment as Britain's top-selling newspaper, claiming that they are "giving
the public what they want". This conclusion is disputed by critics. John Pilger has said that a late-1970s edition of the Daily Mirror, which replaced the usual
celebrity and domestic political news items with an entire issue devoted to his own front-line reporting of the genocide in Pol Pot's Cambodia, not only outsold
The Sun on the day it was issued but became the only edition of the Daily Mirror to ever sell every single copy issued throughout the country, something never
achieved by The Sun.
</item 53>

<item 54>
Sunday Mercury (New York)
The Sunday Mercury (1839–1896) (sometimes referred to as the New York Sunday Mercury) was a weekly Sunday newspaper published in New York City that grew to
become the highest-circulation weekly newspaper (at least by its own claims) in the United States at its peak. It was known for publishing and popularizing the
work of many notable 19th-century writers, including Charles Farrar Browne and Robert Henry Newell, and was the first Eastern paper to publish Mark Twain. It
was also the first newspaper to provide regular coverage of baseball, and was popular for the extensive war correspondence from soldiers it published during the
Civil War.
</item 54>

<item 55>
Archivio di Nuova Scrittura
The library section, preserved at Mart, contains more than 10,000 volumes, among them 600 artist's books and hundreds of futurist first editions, and 500 art
magazines including about 100 international artist's magazines.
</item 55>

<item 56>
La Stampa
La Stampa (meaning "The Press" in English) is an Italian daily newspaper published in Turin, Italy. It is distributed in Italy and other European nations. It is
one of the oldest newspapers in Italy.
</item 56>

<item 57>
Spry Fox
Spry Fox is a video game producing company headquartered in Seattle, United States, that was founded in 2010 by David Edery and Daniel Cook. The company
produced the games Triple Town, a freemium strategy puzzle game with city-building game elements for social networks and mobile devices; Steambirds, a strategy
flying game for mobile devices; Road Not Taken, a roguelike puzzle game; and co-created Realm of the Mad God with Wild Shadow Studios. When Wild Shadow Studios
was acquired by Kabam in June 2012, Spry Fox sold its stake in the game to Kabam as part of the deal.
</item 57>

<item 58>
Kyunghyang Shinmun
The Kyunghyang Shinmun or Kyonghyang Sinmun is a major daily newspaper published in South Korea. It is based in Seoul. The name literally means "Urbi et Orbi
Daily News".
</item 58>

<item 59>
Roy MacSkimming
Born in Ottawa, Ontario and educated at the University of Toronto, MacSkimming broke into book publishing in 1964 at Clarke, Irwin and later co-founded New
Press, one of Canada's leading small presses of the 1970s. He has been books editor and literary columnist at "The Toronto Star", and has contributed to a
number of newspapers and periodicals, including "The Globe and Mail", "The Ottawa Citizen", "Maclean's" and "Saturday Night". MacSkimming has served as
publishing officer with the Canada Council for the Arts, and policy director of the Association of Canadian Publishers.
</item 59>

<item 60>
Hero World Challenge
Hero World Challenge Tournament information Location The Bahamas Established 2000 Course (s) Albany, New Providence (2015 -- 17) Isleworth Golf & Country Club
(2014) Sherwood Country Club (Dec 2000 -- 13) Greyhawk Golf Club (Jan 2000) Par 72 Length 7,302 yards (6,677 m) Tour (s) PGA Tour (unofficial event) Format
Stroke play Prize fund $3,500,000 Month played December Tournament record score Aggregate 262 Jordan Spieth (2014) To par − 26 Jordan Spieth (2014) Current
champion Rickie Fowler
</item 60>

<item 61>
Imperial Palace (novel)
Published in 1930, the year before Bennett's death, the novel follows the daily workings of a hotel modelled on the Savoy Hotel in London. The central
character, Evelyn Orcham, is the director of the hotel.
</item 61>

<item 62>
The Washington Post
The Washington Post is an American daily newspaper founded on December 6, 1877. It is the largest newspaper published in Washington, D.C., the capital city of
the United States, and has a particular emphasis on national politics. Its slogan is ``Democracy Dies in Darkness. ''Daily broadsheet editions are printed for
the District of Columbia, Maryland, and Virginia.
</item 62>

<item 63>
Groove Games
Groove Games was a Canadian developer and publisher of video game. Established in 2001, Groove Games had published more than 20 retail game titles on the PC,
Xbox, and PlayStation 2 platforms.
</item 63>

<item 64>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 64>

<item 65>
In the Shadow of Greatness
In the Shadow of Greatness is a 2012 book written by 33 members of the United States Naval Academy Class of 2002 and published by the United States Naval
Institute. The authors describe how their lives were shaped by their experiences at the Academy, the September 11 attacks, and events following graduation.
</item 65>

<item 66>
Courrier International
Courrier International is a Paris-based French weekly newspaper which translates and publishes excerpts of articles from over 900 international newspapers. It
also has a Portuguese and a Japanese edition. "Courrier Japon" was launched on 17 November 2005 and is published by Kodansha Limited.
</item 66>

<item 67>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 67>

<item 68>
The Revenge of the Shadow King
The Revenge of the Shadow King is the first volume of three books in the Grey Griffins series written in collaborative writing by American authors Derek Benz
and J.S. Lewis, and published by Orchard Books, an imprint of Scholastic Inc. The book follows the story of four friends who form The Order of the Grey Griffin.
</item 68>

<item 69>
Tom Swift in the City of Gold
Tom Swift in the City of Gold, or, or, Marvelous Adventures Underground, is Volume 11 in the original Tom Swift novel series published by Grosset & Dunlap.
</item 69>

<item 70>
Ernest K. Gann
Ernest Kellogg Gann (October 13, 1910 – December 19, 1991) was an American aviator, author, sailor, and conservationist. He is known for his novels "Island in
the Sky" and "The High and the Mighty" and his classic memoir of early commercial aviation "Fate Is the Hunter", all of which were made into major motion
pictures.
</item 70>

<item 71>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 71>

<item 72>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 72>

<item 73>
Dominion Enterprises
Dominion Enterprises is a Norfolk, Virginia-based media and information services company for the automotive, real estate, and travel industries. It has Internet
and printed media operations. Dominion Enterprises was established in September 2006 by Landmark Media Enterprises (formerly Landmark Communications), following
a division of assets of its predecessor company, Trader Publishing, between shared owners Landmark and Cox Enterprises. In September 2017, Dominion Enterprises
sold ForRent.com to CoStar Group for $350 million in cash and $35 million worth of stock. In May 2017, Dominion Domains, division of Dominion Enterprises,
launched new website servicing the domain name industry.
</item 73>

<item 74>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 74>

<item 75>
José Antunes Sobrinho
Brasília has also been the focus of modern-day literature. Published in 2008, The World In Grey: Dom Bosco's Prophecy, by author Ryan J. Lucero, tells an
apocalypticle story based on the famous prophecy from the late 19th century by the Italian saint Don Bosco. According to Don Bosco's prophecy: "Between
parallels 15 and 20, around a lake which shall be formed; A great civilization will thrive, and that will be the Promised Land." Brasília lies between the
parallels 15° S and 20° S, where an artificial lake (Paranoá Lake) was formed. Don Bosco is Brasília's patron saint.
</item 75>

<item 76>
Pig Island (novel)
Pig Island is a novel by British writer Mo Hayder, first published in 2006. The novel is nominally a thriller which mixes elements of the detective novel with
more overt horror influences. It reached number 8 on the "Sunday Times" bestseller lists, the author's highest position to date.
</item 76>

<item 77>
The Bourne Supremacy
The Bourne Supremacy is the second Jason Bourne novel written by Robert Ludlum, first published in 1986. It is the sequel to Ludlum's bestseller "The Bourne
Identity" (1980) and precedes Ludlum's final Bourne novel, "The Bourne Ultimatum" (1990).
</item 77>

<item 78>
In Dubious Battle
In Dubious Battle is a novel by John Steinbeck, written in 1936. The central figure of the story is an activist attempting to organize abused laborers in order
to gain fair wages and working conditions.
</item 78>

<item 79>
New York Giants Radio Network
The New York Giants Radio Network is a broadcast radio network based in New York City, the official radio broadcaster of the New York Giants. The network's
radio broadcasts are currently flagshipped at WFAN, a station owned by CBS Radio. Overflow radio casts air on WCBS, WFAN's corporate sibling
</item 79>

<item 80>
Cover Magazine
Cover Magazine is an album released by the American band Giant Sand on Thrill Jockey Records in 2001. The title references that 11 of the songs are cover
versions.
</item 80>

<item 81>
Chris Gardner
Christopher Paul Gardner (born February 9, 1954) is an American businessman, investor, stockbroker, motivational speaker, author, and philanthropist who, during
the early 1980s, struggled with homelessness while raising his toddler son, Christopher Gardner Jr. Gardner's book of memoirs, The Pursuit of Happyness, was
published in May 2006. The 2006 motion picture The Pursuit of Happyness, directed by Gabriele Muccino and starring Will Smith is based on the book.
</item 81>

<item 82>
Shadow Star
Shadow Star, known in Japan as , is a Japanese manga series created by Mohiro Kitoh, originally serialized in Kodansha's seinen magazine "Afternoon". The
Japanese name is an abbreviation of , which roughly translates to "Corpse of a Star; A Precious Child". In the United States, it was licensed by Dark Horse and
serialized in "Super Manga Blast!".
</item 82>

<item 83>
Ready Player One
Ready Player One is a 2011 LitRPG science fiction novel, and the debut novel of American author Ernest Cline. The story, set in a dystopian 2040s, follows
protagonist Wade Watts on his search for an Easter egg in a worldwide virtual reality game, the discovery of which will lead him to inherit the game creator's
fortune. Cline sold the rights to publish the novel in June 2010, in a bidding war to the Crown Publishing Group (a division of Random House). The book was
published on August 16, 2011. An audiobook was released the same day; it was narrated by Wil Wheaton, who was mentioned briefly in one of the chapters. In 2012,
the book received an Alex Award from the Young Adult Library Services Association division of the American Library Association and won the 2012 Prometheus
Award.
</item 83>

<item 84>
A Lion Among Men
A Lion Among Men is the third novel in Gregory Maguire's "The Wicked Years" and was released in the UK on October 2, 2008, October 8 in the US, and on October
14, 2008 in the rest of Europe.
</item 84>

<item 85>
United States Naval Institute
The United States Naval Institute (USNI), based in Annapolis, Maryland, is a private, non-profit, professional military association that seeks to offer
independent, nonpartisan forums for debate of national defense and security issues. In addition to publishing magazines and books, the Naval Institute holds
several annual conferences.
</item 85>

<item 86>
The Great Lakes Group
The Great Lakes Group (GLG) is an American full-service marine-related transportation company headquartered in Cleveland, Ohio. The Great Lakes Group is the
parent Company to The Great Lakes Towing Company, Great Lakes Shipyard, Tugz International L.L.C., Puerto Rico Towing & Barge Co., Soo Linehandling Services,
Admiral Towing and Barge Company, and Wind Logistics, Inc.
</item 86>

<item 87>
Daily Reporter (Greenfield, Indiana)
The Daily Reporter is an American daily newspaper published Mondays through Saturdays in Greenfield, Indiana. It is owned by Home News Enterprises.
</item 87>

<item 88>
The Globe and Mail
The Globe and Mail is a Canadian newspaper printed in five cities in western and central Canada. With a weekly readership of 2,018,923 in 2015, it is Canada's
most widely read newspaper on weekdays and Saturdays, although it falls slightly behind the Toronto Star in overall weekly circulation because the Star
publishes a Sunday edition while the Globe does not. The Globe and Mail is regarded by some as Canada's ``newspaper of record ''. The newspaper is owned by The
Woodbridge Company, based in Toronto.
</item 88>

<item 89>
Inju: The Beast in the Shadow
Inju: The Beast in the Shadow (French: Inju, la bête dans l'ombre) is a 2008 film by Barbet Schroeder. The film stars Benoît Magimel and Lika Minamoto and was
filmed on location in Tokyo.
</item 89>

<item 90>
Gagosian Gallery
Gagosian is a contemporary art gallery owned and directed by Larry Gagosian. The gallery exhibits some of the most influential artists of the 20th and 21st
centuries. There are 16 gallery spaces: five in New York; three in London; two in Paris; one each in Basel, Beverly Hills, San Francisco, Rome, Athens, Geneva
and Hong Kong.
</item 90>

<item 91>
Inland Valley Daily Bulletin
Donrey Media formed the paper in 1990 by merging the "Progress Bulletin" of Pomona with "The Daily Report" of Ontario. Donrey had owned both papers since 1967.
It is now owned by Digital First Media, who took control of the paper from Donrey in 1999.
</item 91>

<item 92>
Business @ the Speed of Thought
Business @ the Speed of Thought is a book written by Bill Gates and Collins Hemingway in 1999. It discusses how business and technology are integrated, and
explains how digital infrastructures and information networks can help someone get an edge on the competition.
</item 92>

<item 93>
The North Star (anti-slavery newspaper)
The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass.
The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in
Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all,
and we are all Brethren. ''
</item 93>

<item 94>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 94>

<item 95>
Central Library (Kansas City, Missouri)
The Central Library is the main library of the Kansas City Public Library system, which is located in the Library District of Downtown Kansas City, Missouri,
United States. It is situated at 14 West 10th Street, at the corner of West 10th Street and Baltimore Avenue, across Baltimore Avenue from the Kansas City Club
and up from the New York Life Building. It contains the administration of Kansas City's library system.
</item 95>

<item 96>
God's House (film)
The film follows Norman H. Gershman, an American photographer as he travels to Albania, a mostly Muslim country, interviewing and photographing families who
rescued Jews during World War II. Along the way Gershman meets Rexhep Hoxha, a Muslim shopkeeper. Rexhep seeks to fulfill a promise made by his father to the
Jewish family they sheltered during Nazi occupation. With Gershman's help, Rexhep embarks on a journey across cultural and religious divides to return a set of
mysterious books written in Hebrew to the original owners. On his quest, Rexhep discovers the unknown story of his father’s astonishing act of bravery and
selflessness.
</item 96>

<item 97>
A Shadow on the Glass
The series follows the characters Llian, a brilliant chronicler from the College of Histories in Chanthed, and Karan, a young woman who owns the humble lands of
Gothryme. "A Shadow on the Glass" was published in 1998 by Penguin Books.
</item 97>

<item 98>
Shrek!
Shrek! is a picture book published in 1990 by American book writer and cartoonist William Steig, about a repugnant and monstrous green creature who leaves home
to see the world and ends up saving a princess. The name "Shrek" is the romanization of the Yiddish word שרעק, corresponding to German "" and meaning "fear" or
"fright", but also used as a common exclamation, often in the form "Oy Shrek!".
</item 98>

<item 99>
José Ortega Spottorno
José Ortega Spottorno (November 13, 1916 – February 18, 2002) was a Spanish journalist and publisher. Born in Madrid to famous philosopher José Ortega y Gasset
and Rosa Spottorno Topete, José Ortega Spottorno was the founder of affordable paperback publishing firm Alianza Editorial and the Spanish daily newspaper "El
País", which quickly became the bestselling Spanish newspaper, a crown it holds to this day. He was survived by his wife, Simone Ortega, and three children, one
of whom works as a journalist for "El País".
</item 99>

<item 100>
Insanely Twisted Shadow Planet
Insanely Twisted Shadow Planet is a shooter puzzle video game developed by Shadow Planet Productions (Fuelcell Games/Gagne International) and published by
Microsoft Studios for Xbox 360 and Microsoft Windows. A self-published DRM-free version with soundtrack included was featured in the Humble Indie Bundle 13.
</item 100>
=== END ITEM id=7e63596b4b4cc743 ===
