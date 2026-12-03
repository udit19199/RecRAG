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

=== ITEM id=9215b9a7e097d585 ===
Gold sentences and facts:
Sentence 0: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 0.0: MVP voting takes place before the postseason.
  Fact 0.1: MVP results are not announced until after the World Series.
  Fact 0.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 0.3: The BBWAA reduced that number to two per league city in 1961.
  Fact 0.4: The BBWAA does not offer a clear-cut definition of what "most valuable" means.
  Fact 0.5: The BBWAA leaves the judgment of what "most valuable" means to the individual voters.
Sentence 1: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 1.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 1.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 1.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 1.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 1.4: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 1.5: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 18 World Series and won 6.
  Fact 1.6: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.
Sentence 2: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 2.0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx.
  Fact 2.1: The New York Yankees compete in Major League Baseball as a member club of the American League East division.
  Fact 2.2: The New York Yankees are one of two major league clubs based in New York City.
  Fact 2.3: The other major league club based in New York City is the National League's New York Mets.
  Fact 2.4: In the season, the club began play in the AL as the Baltimore Orioles.
  Fact 2.5: That original Baltimore Orioles club was not related to the modern Baltimore Orioles.
  Fact 2.6: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 2.7: Frank Farrell and Bill Devery moved the franchise to New York City and renamed the club the New York Highlanders.
  Fact 2.8: The Highlanders were officially renamed the Yankees.
Sentence 3: The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
  Fact 3.0: The 2018 Major League Baseball season began on March 29, 2018.
  Fact 3.1: The 2018 Major League Baseball season is scheduled to end on September 30.
  Fact 3.2: The 2018 Postseason will begin on October 2.
  Fact 3.3: The 2018 World Series is set to begin on October 23.
  Fact 3.4: A potential Game 7 of the 2018 World Series is scheduled on October 31.

Retrieved items:
<item 1>
Graph query row:
team: National Basketball Association
event: 2017–18 NBA season
date: October 17, 2017 – April 11, 2018
relationship: RELATED_TO
</item 1>

<item 2>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 2>

<item 3>
Major League Baseball schedule
The Major League Baseball (MLB) season schedule consists of 162 games for each of the 30 teams in the American League (AL) and National League (NL), played over
approximately six months -- a total of 2,430 games, plus the postseason. The regular season runs from late March / early April to late September / early
October, followed by the postseason which can run to early November. The season begins with the official Opening Day, and, as of 2018, runs 261⁄2 weeks through
the last Sunday of September or first Sunday of October. One or more International Opener games may be scheduled outside the United States before the official
Opening Day. It is possible for a given team to play a maximum of 20 games in the postseason in a given year, provided the team is a wild card and advances to
each of the Division Series, Championship Series, and World Series with each series going the distance (5 games in the Division Series, 7 games in the League
Championship Series / World Series).
</item 3>

<item 4>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 4>

<item 5>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 5>

<item 6>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosted a game against the
Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played on February
18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14, 2018.
</item 6>

<item 7>
Opening Day
Major League Baseball had most of its teams open the 2011 season on a Thursday (March 31) or Friday (April 1) rather than the traditional Monday, in order to
prevent the World Series from extending into November. Similarly, most teams opened the 2012 season on Thursday (April 5) or Friday (April 6). However,
subsequent seasons through 2017 returned to Monday openers for most teams. For the 2018 season, all 30 teams were scheduled to open the season on Thursday,
March 29 (the earliest domestic start for a regular season in MLB history, and the first time since 1968 that all major league teams were scheduled to start the
season on the same day, although two games were subsequently rained out and postponed to Friday, March 30).
</item 7>

<item 8>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 8>

<item 9>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 9>

<item 10>
Opening Day
Opening Day is the day on which professional baseball leagues begin their regular season. For Major League Baseball and most of the minor leagues, this day
typically falls during the first week of April.
</item 10>
=== END ITEM id=9215b9a7e097d585 ===

=== ITEM id=81b6050b18da71f7 ===
Gold sentences and facts:
Sentence 0: Robert Wesley (Bob) Steele (March 29, 1894 in Cassburn, Ontario – January 27, 1962 in Ocala, Florida) was a Major League Baseball pitcher who played in 4 seasons. He played for the St. Louis Cardinals in 1916–1917, the Pittsburgh Pirates in 1917–1918 and the New York Giants in 1918–1919.
  Fact 0.0: Robert Wesley (Bob) Steele was born March 29, 1894 in Cassburn, Ontario.
  Fact 0.1: Bob Steele died January 27, 1962 in Ocala, Florida.
  Fact 0.2: Bob Steele was a Major League Baseball pitcher.
  Fact 0.3: Bob Steele played in 4 seasons.
  Fact 0.4: Bob Steele played for the St. Louis Cardinals in 1916–1917.
  Fact 0.5: Bob Steele played for the Pittsburgh Pirates in 1917–1918.
  Fact 0.6: Bob Steele played for the New York Giants in 1918–1919.
Sentence 1: Ocala (/ oʊ ˈkælə / oh - KAL - ə) is a city located in Northern Florida. As of the 2013 census, its population, estimated by the United States Census Bureau, was 57,468, making it the 45th most populated city in Florida.
  Fact 1.0: Ocala is a city located in Northern Florida.
  Fact 1.1: As of the 2013 census, Ocala's population, estimated by the United States Census Bureau, was 57,468.
  Fact 1.2: Ocala is the 45th most populated city in Florida.

Retrieved items:
<item 1>
Pinellas County, Florida
Pinellas County is a county located in the state of Florida. As of the 2010 census, the population was 916,542. The county is part of the Tampa -- St.
Petersburg -- Clearwater, Florida Metropolitan Statistical Area. Clearwater is the county seat, and St. Petersburg is the largest city.
</item 1>

<item 2>
Old Sparky
It was the sole means of execution in Florida from 1924 until 2000, when the Florida State Legislature, under pressure from the U.S. Supreme Court, signed
lethal injection into law. Although no one has been executed in this manner since 1999, prisoners awaiting execution on Florida's death row may still be
electrocuted at their request. It is currently located in Florida State Prison on the outskirts of Starke. It was notorious for frequent malfunctions in the
1990s, namely in the cases of Jesse Tafero (executed May 4, 1990), Pedro Medina (executed March 25, 1997) and Allen Lee Davis (executed July 8, 1999).
Reportedly, six - inch flames shot out of Tafero's head and 12 - inch flames shot out of Medina's head, raising the question whether use of the electric chair
was cruel and unusual punishment. After the Medina execution, Florida Attorney General Bob Butterworth commented, ``People who wish to commit murder, they'd
better not do it in the state of Florida because we may have a problem with the electric chair. ''
</item 2>

<item 3>
Bee Ridge Woman's Club
The Bee Ridge Woman's Club is a historic woman's club in Sarasota, Florida, United States. The club was founded in 1915 as the Get-Together-Club and took its
name as Bee Ridge Woman's club in 1917. In 1922 construction began on a clubhouse and the building was completed in 1923. It is located at 4919 Andrew Avenue.
On February 10, 1995, it was added to the U.S. National Register of Historic Places.
</item 3>

<item 4>
Royal Palm Estates, Florida
Royal Palm Estates is a census-designated place (CDP) in Palm Beach County, Florida, United States. The population was 3,583 at the 2000 census.
</item 4>

<item 5>
Florida
Florida i/ˈflɒrɪdə/ (Spanish for "flowery land") is a state located in the southeastern region of the United States. The state is bordered to the west by the
Gulf of Mexico, to the north by Alabama and Georgia, to the east by the Atlantic Ocean, and to the south by the Straits of Florida and the sovereign state of
Cuba. Florida is the 22nd most extensive, the 3rd most populous, and the 8th most densely populated of the United States. Jacksonville is the most populous city
in Florida, and the largest city by area in the contiguous United States. The Miami metropolitan area is the eighth-largest metropolitan area in the United
States. Tallahassee is the state capital.
</item 5>

<item 6>
Broward Correctional Institution
The Broward Correctional Institution (BCI) was a correctional facility located in the former Country Estates CDP and in Southwest Ranches, Florida, operated by
the Florida Department of Corrections. The Region IV Correctional Facility Office is located on the grounds of Broward Correctional Institution in the former
Country Estates CDP. The prison was in proximity to Pembroke Pines. It was located along Sheridan Street, near U.S. Route 27.
</item 6>

<item 7>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 7>

<item 8>
Immokolee
Immokolee (also known as the Dorothy Binney Palmer House) is a historic home in Fort Pierce, Florida. It is located at 8431 Immokolee Road. On July 29, 1994, it
was added to the U.S. National Register of Historic Places.
</item 8>

<item 9>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 9>

<item 10>
Chris Meffert
Born in Ocala, Florida, Meffert graduated from Ocala High School. He then received his bachelor's degree from Florida State University and his law degree from
the Florida State University College of Law. He served as an assistant attorney general of Florida and then practiced law. In 1977, Meffert served as Mayor of
Ocala, Florida and was a Democrat. From 1980 to 1988, he served in the Florida House of Representatives. Meffert worked as a lobbyist and then was appointed
executive director of the Florida State Boxing Commission. Meffert died in Salt Springs, Florida in 2014. He had recently been diagnosed with amyotrophic
lateral sclerosis (ALS).
</item 10>

<item 11>
Ocala, Florida
Ocala (/ oʊ ˈkælə / oh - KAL - ə) is a city located in Northern Florida. As of the 2013 census, its population, estimated by the United States Census Bureau,
was 57,468, making it the 45th most populated city in Florida.
</item 11>

<item 12>
Bob Steele (baseball)
Robert Wesley (Bob) Steele (March 29, 1894 in Cassburn, Ontario – January 27, 1962 in Ocala, Florida) was a Major League Baseball pitcher who played in 4
seasons. He played for the St. Louis Cardinals in 1916–1917, the Pittsburgh Pirates in 1917–1918 and the New York Giants in 1918–1919.
</item 12>

<item 13>
Battle of Olustee
The Battle of Olustee or Battle of Ocean Pond was fought in Baker County, Florida on February 20, 1864, during the American Civil War. It was the only major
battle fought in Florida during the war.
</item 13>

<item 14>
Burnt Store Marina, Florida
Burnt Store Marina is a census-designated place (CDP) in Lee County, Florida, United States. The population was 1,271 at the 2000 census. It is part of the Cape
Coral-Fort Myers, Florida Metropolitan Statistical Area.
</item 14>

<item 15>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 15>

<item 16>
Villas, Florida
Villas is a census designated place (CDP) in Lee County, Florida, United States. The population was 11,346 at the 2000 census. It is part of the Cape Coral-Fort
Myers, Florida Metropolitan Statistical Area.
</item 16>

<item 17>
Solana, Florida
Solana is an unincorporated community and census-designated place (CDP) in Charlotte County, Florida, United States. The population was 742 at the 2010 census.
It is part of the Punta Gorda, Florida Metropolitan Statistical Area.
</item 17>

<item 18>
Vestal Goodman
Vestal Goodman died at the age 74 of complications from influenza while on Christmas vacation in Florida with her family. She died in the ambulance on the way
to the hospital in Celebration, Florida. Her son Rick said it was very appropriate for her death that it would happen in a place called Celebration.
</item 18>

<item 19>
WaterColor, Florida
WaterColor is an unincorporated master-planned community located in Seagrove Beach on the Northwest Gulf Coast of Florida, United States near Destin. This
Southern resort and residential community was planned by Cooper, Robertson & Partners, under the direction of The St. Joe Company. The St. Joe Company has owned
the land since 1927. WaterColor is located in Walton County.
</item 19>

<item 20>
Lanark Village, Florida
Lanark Village is an unincorporated community in Franklin County, Florida, United States, located along U.S. 98 on St. James Island, on the Gulf of Mexico.
</item 20>
=== END ITEM id=81b6050b18da71f7 ===

=== ITEM id=928d2c211a3e4787 ===
Gold sentences and facts:
Sentence 0: Although the intensity of the bombing was not as great as prewar expectations so an equal comparison is impossible, no psychiatric crisis occurred because of the Blitz even during the period of greatest bombing of September 1940. An American witness wrote "By every test and measure I am able to apply, these people are staunch to the bone and won't quit ... the British are stronger and in a better position than they were at its beginning". People referred to raids as if they were weather, stating that a day was "very blitzy".:75,261 However, another American who visited Britain, the publisher Ralph Ingersoll, wrote soon after the Blitz eased on 15 September that:
  Fact 0.0: The intensity of the bombing in the Blitz was not as great as prewar expectations.
  Fact 0.1: An equal comparison of the Blitz bombing to prewar expectations is impossible.
  Fact 0.2: No psychiatric crisis occurred because of the Blitz, even during the period of greatest bombing of September 1940.
  Fact 0.3: An American witness wrote "By every test and measure I am able to apply, these people are staunch to the bone and won't quit ... the British are stronger and in a better position than they were at its beginning".
  Fact 0.4: People referred to raids as if they were weather.
  Fact 0.5: People stated that a day was "very blitzy".
  Fact 0.6: Ralph Ingersoll, an American publisher who visited Britain, wrote soon after the Blitz eased on 15 September.
Sentence 1: One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
  Fact 1.0: One key measure is the real median level.
  Fact 1.1: The real median level means half of households have income above that level and half below, adjusted for inflation.
  Fact 1.2: According to the Census, the real median level was $59,039 in 2016.
  Fact 1.3: The real median level in 2016 was a record high.
  Fact 1.4: The two-year percentage increase in the real median level was the largest on record.

Retrieved items:
<item 1>
Switzerland
Switzerland is one of the richest and wealthiest countries in the world. Switzerland ranks top or close to the top in several metrics of national performance,
including government transparency, civil liberties, quality of life, economic competitiveness, and human development. It has the highest nominal wealth
(financial and non-financial assets) per adult in the world according to Credit Suisse and the eighth-highest per capita gross domestic product on the IMF list.
Zürich and Geneva have each been ranked among the top cities with the highest quality of life in the world, with the former ranked 2nd globally, according to
Mercer.
</item 1>

<item 2>
The Blitz
Although the intensity of the bombing was not as great as prewar expectations so an equal comparison is impossible, no psychiatric crisis occurred because of
the Blitz even during the period of greatest bombing of September 1940. An American witness wrote "By every test and measure I am able to apply, these people
are staunch to the bone and won't quit ... the British are stronger and in a better position than they were at its beginning". People referred to raids as if
they were weather, stating that a day was "very blitzy".:75,261 However, another American who visited Britain, the publisher Ralph Ingersoll, wrote soon after
the Blitz eased on 15 September that:
</item 2>

<item 3>
Household income in the United States
One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the
Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
</item 3>

<item 4>
Income in the United Kingdom
According to the OECD the average household net - adjusted disposable income per capita is $27,029 a year (in USD, ranked 14 / 36 OECD countries), the average
household net financial wealth per capita is estimated at $60,778 (in USD, ranked 8 / 36), and the average net - adjusted disposable income of the top 20% of
the population is an estimated $57,010 a year, whereas the bottom 20% live on an estimated $10,195 a year giving a ratio of 5.6 (in USD, ranked 25 / 36).
</item 4>

<item 5>
Milwaukee
The median income for a household in the city is $32,216, and the median income for a family is $37,879. Males have a median income of $32,244 versus $26,013
for females. The per capita income for the city is $16,181. 21.3% of the population and 17.4% of families are below the poverty line. In 2010, rent increased an
averaged 3% for home renters in Milwaukee. Out of the total population, 31.6% of those under the age of 18 and 11.0% of those 65 and older are living below the
poverty line.
</item 5>

<item 6>
Estonia
As a member of the European Union, Estonia is considered a high-income economy by the World Bank. The GDP (PPP) per capita of the country, a good indicator of
wealth, was in 2015 $28,781 according to the IMF, between that of Slovak Republic and Lithuania, but below that of other long-time EU members such as Italy or
Spain. The country is ranked 8th in the 2015 Index of Economic Freedom, and the 4th freest economy in Europe. Because of its rapid growth, Estonia has often
been described as a Baltic Tiger beside Lithuania and Latvia. Beginning 1 January 2011, Estonia adopted the euro and became the 17th eurozone member state.
</item 6>

<item 7>
Switzerland
Switzerland has a stable, prosperous and high-tech economy and enjoys great wealth, being ranked as the wealthiest country in the world per capita in multiple
rankings. In 2011 it was ranked as the wealthiest country in the world in per capita terms (with "wealth" being defined to include both financial and
non-financial assets), while the 2013 Credit Suisse Global Wealth Report showed that Switzerland was the country with the highest average wealth per adult in
2013. It has the world's nineteenth largest economy by nominal GDP and the thirty-sixth largest by purchasing power parity. It is the twentieth largest
exporter, despite its small size. Switzerland has the highest European rating in the Index of Economic Freedom 2010, while also providing large coverage through
public services. The nominal per capita GDP is higher than those of the larger Western and Central European economies and Japan. If adjusted for purchasing
power parity, Switzerland ranks 8th in the world in terms of GDP per capita, according to the World Bank and IMF (ranked 15th according to the CIA
Worldfactbook).
</item 7>

<item 8>
Philadelphia
According to the Census Bureau, the median household income in 2013 was $36,836, down 7.9 percent from 2008 when the median household income was $40,008 (in
2013 dollars). For comparison, the median household income among metropolitan areas was $60,482, down 8.2 percent in the same period, and the national median
household income was $55,250, down 7.0 percent from 2008. The city's wealth disparity is evident when neighborhoods are compared. Residents in Society Hill had
a median household income of $93,720 while residents in one of North Philadelphia's districts reported the lowest median household income, $14,185.
</item 8>

<item 9>
Society of Communist Czechoslovakia
Czechoslovakia, of all the East European countries, entered the postwar era with a relatively balanced social structure and an equitable distribution of
resources. Despite some poverty, overall it was a country of relatively well-off workers, small-scale producers, farmers, and a substantial middle class. Nearly
half the population was in the middle-income bracket. Ironically, perhaps, it was balanced and relatively prosperous Czechoslovakia that carried nationalization
and income redistribution further than any other East European country. By the mid-1960s, the complaint was that leveling had gone too far. Earning
differentials between blue-collar and white-collar workers were lower than in any other country in Eastern Europe. Further, equitable income distribution was
combined in the late 1970s with relative prosperity. Along with East Germany and Hungary, Czechoslovakia enjoyed one of the highest standards of living of any
of the Warsaw Pact countries through the 1980s.
</item 9>

<item 10>
Household income in the United States
Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the
mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all
households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends
to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US
Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
</item 10>
=== END ITEM id=928d2c211a3e4787 ===

=== ITEM id=871f930d88a14eea ===
Gold sentences and facts:
Sentence 0: The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26 wins. The second - longest winning streak is 22 by the 2017 Cleveland Indians, which is still ongoing and the American League record. The Chicago Cubs franchise has won 21 games twice, once in 1880 when they were the Chicago White Stockings and once in 1935.
  Fact 0.0: The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history, at 26 wins.
  Fact 0.1: The second-longest winning streak is 22, by the 2017 Cleveland Indians.
  Fact 0.2: The 2017 Cleveland Indians' 22-game winning streak is still ongoing.
  Fact 0.3: The 2017 Cleveland Indians' 22-game winning streak is the American League record.
  Fact 0.4: The Chicago Cubs franchise has won 21 games in a row twice.
  Fact 0.5: The Chicago Cubs won 21 games in a row once in 1880, when they were the Chicago White Stockings.
  Fact 0.6: The Chicago Cubs won 21 games in a row once in 1935.
Sentence 1: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 1.0: The New York Yankees are an American professional baseball team based in the Bronx, New York City.
  Fact 1.1: The New York Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 1.2: The New York Yankees are one of two major league clubs based in New York City.
  Fact 1.3: The other major league club based in New York City is the National League's New York Mets.
  Fact 1.4: In the season, the club began play in the AL as the Baltimore Orioles.
  Fact 1.5: The Baltimore Orioles of that era had no relation to the modern Baltimore Orioles.
  Fact 1.6: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 1.7: Frank Farrell and Bill Devery moved the franchise to New York City.
  Fact 1.8: Frank Farrell and Bill Devery renamed the club the New York Highlanders.
  Fact 1.9: The Highlanders were officially renamed the Yankees in an unstated year.
Sentence 2: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 2.0: MVP voting takes place before the postseason.
  Fact 2.1: MVP results are not announced until after the World Series.
  Fact 2.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 2.3: The BBWAA reduced the number of writers polled to two per league city in 1961.
  Fact 2.4: The BBWAA does not offer a clear-cut definition of what 'most valuable' means.
  Fact 2.5: The BBWAA leaves the judgment of what 'most valuable' means to the individual voters.
Sentence 3: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 3.0: The New York Yankees have played in 40 World Series in the American League and won 27.
  Fact 3.1: The Philadelphia / Kansas City / Oakland Athletics have played in 14 American League World Series and won 9.
  Fact 3.2: The Boston Red Sox have played in 12 World Series and won 8.
  Fact 3.3: The Boston Red Sox's World Series appearances include the first World Series.
  Fact 3.4: The St. Louis Cardinals have appeared in 19 National League World Series and won 11.
  Fact 3.5: The New York / San Francisco Giants have played in 20 National League World Series and won 8.
  Fact 3.6: The Brooklyn / Los Angeles Dodgers have appeared in 18 National League World Series and won 6.
  Fact 3.7: The Cincinnati Reds have appeared in 9 National League World Series and won 5.

Retrieved items:
<item 1>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 1>

<item 2>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 2>

<item 3>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26, with a tie in - between the 14th and 15th win. The record for the
longest winning streak by an American League team is held by the 2017 Cleveland Indians at 22. The Chicago Cubs franchise has won 21 games twice, once in 1880
when they were the Chicago White Stockings and once in 1935.
</item 3>

<item 4>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26 wins. The second - longest winning streak is 22 by the 2017
Cleveland Indians, which is still ongoing and the American League record. The Chicago Cubs franchise has won 21 games twice, once in 1880 when they were the
Chicago White Stockings and once in 1935.
</item 4>

<item 5>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (626), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 5>

<item 6>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 6>

<item 7>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 7>

<item 8>
List of Major League Baseball single-game grand slam leaders
Every team which had a player hit two grand slams won their milestone games. These games have resulted in other single - game MLB records being set due to the
extreme offensive performance. Lazzeri, for example, proceeded to hit a third home run in the game and finished with a total of eleven runs batted in, an
American League record. Fernando Tatís became the only player to hit two grand slams in the same inning, when he attained the milestone, slugging two in the
third inning for the St. Louis Cardinals on April 23, 1999. In achieving the feat, he also set a new major league record with eight runs batted in a single
inning.
</item 8>

<item 9>
Houston Astros
The Astros clinched their first division title as a member of the American League West division, and first division title overall since 2001. They also became
the first team in Major League history to win three different divisions, the National League West in 1980 and 1986, the National League Central from 1997 --
1999 and 2001, and now the American League West in 2017. On September 29, the Astros won their 100th game of the season, the second time the Astros finished a
season with over 100 wins (the other time was in 1998). They finished 101 -- 61 (with a 21 - game lead in the division), and faced the Red Sox in the second
round of the AL playoffs. The Astros defeated the Red Sox three games to one, and advanced to the American League Championship Series against the New York
Yankees. The Astros won the ALCS four games to three, and advanced to the World Series to play against the Los Angeles Dodgers. The Astros defeated the Dodgers
in the deciding seventh game of the World Series, winning the first championship in franchise history.
</item 9>

<item 10>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 10>

<item 11>
Cleveland Indians
The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club
of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in
Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along
with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all
30 current Major League teams.
</item 11>

<item 12>
List of Major League Baseball career strikeouts by batters leaders
Reggie Jackson holds the record for the most career strikeouts by a batter with 2,597. Jim Thome (2,548), Adam Dunn (2,379), Sammy Sosa (2,306), Alex Rodriguez
(2,287) and Andres Galarraga (2,003) are the only other hitters to strikeout over 2,000 times.
</item 12>

<item 13>
List of Major League Baseball career on-base percentage leaders
Barry Bonds led the National League (NL) in ten seasons, a NL record. Williams also posted the then - highest single - season on - base percentage of. 5528 in
1941, a record that stood for 61 years until Bonds broke it with a. 5817 OBP in 2002. Bonds broke his own record in 2004, setting the current single - season
mark of. 6094.
</item 13>

<item 14>
No-hitter
There have been two postseason no - hitters in MLB history, one by a pitcher from each league. For the AL, on October 8, 1956, Don Larsen of the New York
Yankees threw a perfect game in Game 5 of that year's World Series against the Brooklyn Dodgers. The feat had nearly been accomplished nine years earlier by the
Yankees' Bill Bevens, who came within one out of a no - hitter (though not a perfect game) against the Brooklyn Dodgers in Game 4 of the 1947 World Series, only
to lose the game on a pinch - hit double by Cookie Lavagetto. There have been other one - hitters in the World Series, with the lone hit coming earlier in the
game than in Bevens' effort. On October 6, 2010, Roy Halladay of the Philadelphia Phillies, in the first postseason appearance of his career, threw the second
no - hitter in postseason history, and first in the NL, in Game 1 of the Phillies' NLDS against the Cincinnati Reds.
</item 14>

<item 15>
Tom Brady
Brady has been honored with four Super Bowl MVP awards (Super Bowl XXXVI, XXXVIII, XLIX, and LI), the most ever by a single player, has won two league MVP
awards (2007 and 2010), has been selected to 12 Pro Bowls, and has led his team to more division titles (14) than any other quarterback in NFL history. As of
the end of the 2016 season, Brady is fourth all - time in career passing yards, fourth in career touchdown passes, and third in career passer rating. His career
postseason record is 25 -- 9, winning more playoff games than any other quarterback, and he has appeared in more playoff games than any player at any position.
Brady has never had a losing season as a starting quarterback in the NFL. His combined regular - season and postseason wins are also the most of any quarterback
in NFL history. Because of his accomplishments and accolades, many analysts and sportswriters consider Brady to be among the greatest quarterbacks of all time.
Due to his late draft selection, Brady is considered to be the biggest ``steal ''in the history of the NFL Draft.
</item 15>

<item 16>
Buster Posey
308 Hits 1,160 Home runs 128 Runs batted in 594 Teams San Francisco Giants (2009 -- present) Career highlights and awards 5 × All - Star (2012, 2013, 2015 --
2017) 3 × World Series champion (2010, 2012, 2014) NL MVP (2012) NL Rookie of the Year (2010) 3 × Silver Slugger Award (2012, 2014, 2015) Gold Glove Award
(2016) NL Hank Aaron Award (2012) NL Comeback Player of the Year (2012) NL batting champion (2012) Golden Spikes Award (2008) Dick Howser Trophy (2008) Medals
(hide) Men's baseball Representing United States World Baseball Classic 2017 Los Angeles Team
</item 16>

<item 17>
50 home run club
In Major League Baseball (MLB), the 50 home run club is the group of batters who have hit 50 or more home runs in a single season. Babe Ruth was the first to
achieve this, doing so in 1920. By reaching the milestone, he also became the first player to hit 30 and then 40 home runs in a single - season, breaking his
own record of 29 from the 1919 season. Ruth subsequently became the first player to reach the 50 home run club on four occasions, repeating the achievement in
1921, 1927 and 1928. He remained the only player to accomplish this until Mark McGwire and Sammy Sosa matched his feat in 1999 and 2001, respectively, thus
becoming the only players to achieve four consecutive 50 home run seasons. Barry Bonds hit the most home runs to join the club, collecting 73 in 2001. The most
recent player to reach the milestone is Giancarlo Stanton.
</item 17>

<item 18>
Chicago Cubs
In June, 1998 Sammy Sosa exploded into the pursuit of Roger Maris' home run record. Sosa had 13 home runs entering the month, representing less than half of
Mark McGwire's total. Sosa had his first of four multi-home run games that month on June 1, and went on to break Rudy York's record with 20 home runs in the
month, a record that still stands. By the end of his historic month, the outfielder's 33 home runs tied him with Ken Griffey, Jr. and left him only four behind
McGwire's 37. Sosa finished with 66 and won the NL MVP Award.
</item 18>

<item 19>
2,000-yard club
MVP OPOY HOF Retired Ref 1973 O.J. Simpson Buffalo Bills 14 332 2,003 12 6.0 143.1 7 Yes Yes 1985 Yes 1984 Eric Dickerson Los Angeles Rams 16 379 2,105 14 5.6
131.6 14 No No 1999 Yes 1997 Barry Sanders Detroit Lions 16 335 2,053 11 6.1 128.3 Yes Yes Yes 1998 Terrell Davis Denver Broncos 16 392 2,008 21 5.1 125.5 Yes
Yes 2017 Yes 5 2003 Jamal Lewis Baltimore Ravens 16 387 2,066 14 5.3 129.1 8 No Yes No Yes 6 2009 Chris Johnson Tennessee Titans 16 358 2,006 14 5.6 125.4 No
Yes N / E No 7 2012 Adrian Peterson Minnesota Vikings 16 348 2,097 12 6.0 131.1 Yes Yes N / E No
</item 19>

<item 20>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 20>

<item 21>
Atlanta Braves
From 1991 to 2005, the Braves were one of the most successful teams in baseball, winning division titles an unprecedented 14 consecutive times (omitting the
strike - shortened 1994 season in which there were no official division champions), and producing the greatest pitching rotation in the history of baseball. The
Braves won the NL West 1991 -- 93 and the NL East 1995 -- 2005, and they returned to the playoffs as the National League Wild Card in 2010. The Braves advanced
to the World Series five times in the 1990s, winning the title in 1995. Since their debut in the National League in 1876, the franchise has won 17 divisional
titles, 17 National League pennants, and three World Series championships -- in 1914 as the Boston Braves, in 1957 as the Milwaukee Braves, and in 1995 in
Atlanta. The Braves are the only Major League Baseball franchise to have won the World Series in three different home cities.
</item 21>

<item 22>
Longest NCAA Division I football winning streaks
In American college football the longest NCAA Division I winning streak is held by the University of Oklahoma Sooners, who won 47 consecutive games between 1953
and 1957. The longest FCS winning streak is held by the North Dakota State Bison who won 33 consecutive games between 2012 and 2014.
</item 22>

<item 23>
Home run
Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run
ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks,
Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver
Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside
Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field
at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
</item 23>

<item 24>
Barry Bonds
298 Home runs 762 Hits 2,935 Runs batted in 1,996 Stolen bases 514 Teams Pittsburgh Pirates (1986 -- 1992) San Francisco Giants (1993 -- 2007) Career highlights
and awards 14 × All - Star (1990, 1992 -- 1998, 2000 -- 2004, 2007) 7 × NL MVP (1990, 1992, 1993, 2001 -- 2004) 8 × Gold Glove Award (1990 -- 1994, 1996 --
1998) 12 × Silver Slugger Award (1990 -- 1994, 1996, 1997, 2000 -- 2004) 3 × NL Hank Aaron Award (2001, 2002, 2004) 2 × NL batting champion (2002, 2004) 2 × NL
home run leader (1993, 2001) NL RBI leader (1993) MLB records 762 career home runs 73 home runs in a season 2,558 career walks 688 career intentional walks
</item 24>

<item 25>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 25>

<item 26>
Willie Mays
Mays won two National League (NL) Most Valuable Player (MVP) awards, ended his career with 660 home runs - third at the time of his retirement and currently
fifth all - time - and won a record - tying 12 Gold Glove awards beginning in 1957, when the award was introduced.
</item 26>

<item 27>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 27>

<item 28>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 28>

<item 29>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (613), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 29>

<item 30>
List of Major League Baseball career on-base percentage leaders
In baseball statistics, on - base percentage (OBP) is a measure of how often a batter reaches base for any reason other than a fielding error, fielder's choice,
dropped or uncaught third strike, fielder's obstruction, or catcher's interference. OBP is calculated in Major League Baseball (MLB) by dividing the sum of
hits, walks, and times hit by a pitch by the sum of at - bats, walks, times hit by pitch and sacrifice flies. A hitter with a. 400 on - base percentage is
considered to be great and rare; only 55 players in MLB history with at least 3,000 career plate appearances (PA) have maintained such an OBP. Left fielder Ted
Williams, who played 19 seasons for the Boston Red Sox, has the highest career on - base percentage,. 4817, in MLB history. Williams led the American League
(AL) in on - base percentage in twelve seasons, the most such seasons for any player in the major leagues. Barry Bonds led the National League (NL) in ten
seasons, a NL record.
</item 30>

<item 31>
List of National Basketball Association longest winning streaks
This is a list of the longest winning streaks in National Basketball Association (NBA) history. The list includes streaks that started at the end of one season
and carried over into the following season. There are two lists, streaks that consist entirely of regular - season games and streaks made up of playoff games
only. The Los Angeles Lakers hold the record for the longest winning streak in NBA history. They won 33 straight games in the 1971 -- 72 season, compiling a
season - best 69 -- 13 record and went on to win the NBA Finals. In the 2016 -- 17 season, the Golden State Warriors posted a season - best 67 -- 15 regular -
season record and began the 2017 playoffs with a 15 game win - streak, the most consecutive wins in NBA playoff history. They went on to win the NBA
Championship with a 16 -- 1 (. 941 winning percentage) record, the best playoff record in NBA history.
</item 31>

<item 32>
New York Yankees
During the off - season, the Yankees retooled their roster with several star free agent acquisitions, including CC Sabathia, Mark Teixeira, and A.J. Burnett. At
the beginning of the 2009 season, the Yankees opened the new Yankee Stadium, located just a block north on River Avenue from their former home. The Yankees set
a major league record by playing error - free ball for 18 consecutive games from May 14 to June 1, 2009. The Yankees finished first in the AL East. In the ALDS
they defeated the Twins in a sweep before moving on to the ALCS where the Yankees defeated Angels in six games. They defeated the defending champions, the
Philadelphia Phillies, in Game 6 of the World Series 7 -- 3, to take the series 4 -- 2, their 27th World Series title.
</item 32>

<item 33>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 33>

<item 34>
List of Major League Baseball single-game hits leaders
43 different players have recorded at least six hits in an extra-inning Major League Baseball (MLB) game to date. Only Jimmie Foxx has accomplished the feat
more than once in his career and no player has ever amassed more than nine hits in a game, with Johnny Burnett holding that distinction. Kirby Puckett is the
only player to collect six hits in both a nine - inning and an extra-inning game.
</item 34>

<item 35>
Derek Jeter
310 Hits 3,465 Home runs 260 Runs batted in 1,311 Teams New York Yankees (1995 -- 2014) Career highlights and awards 14 × All - Star (1998 -- 2002, 2004, 2006
-- 2012, 2014) 5 × World Series champion (1996, 1998 -- 2000, 2009) World Series MVP (2000) AL Rookie of the Year (1996) 5 × Gold Glove Award (2004 -- 2006,
2009 -- 2010) 5 × Silver Slugger Award (2006 -- 2009, 2012) 2 × AL Hank Aaron Award (2006, 2009) Roberto Clemente Award (2009) New York Yankees No. 2 retired
New York Yankees captain (2003 -- 2014)
</item 35>

<item 36>
List of WWE Champions
The championship is generally contested in professional wrestling matches, in which participants execute scripted finishes rather than contend in direct
competition. Some reigns were held by champions using a ring name, while others use their real name. The first champion was Buddy Rogers, who won the
championship in 1963. The champion with the single longest reign is Bruno Sammartino with a reign of 2,803 days, while the record for longest combined reign is
also held by Sammartino at 4,040. The current champion is AJ Styles, who is in his second reign. He won the championship by defeating Jinder Mahal on SmackDown
in Manchester, England on November 7, 2017.
</item 36>

<item 37>
List of Major League Baseball single-game home run leaders
Writers of Sporting News described hitting four home runs in a single Major League Baseball (MLB) game as ``baseball's greatest single - game accomplishment ''.
Eighteen players have accomplished the feat to date, the most recent being J.D. Martinez of the Arizona Diamondbacks on September 4, 2017 against the Los
Angeles Dodgers. No player has done this more than once in his career and no player has ever hit more than four in a game. Bobby Lowe was the first to hit four
home runs in a single game, doing so on May 30, 1894. Fans were reportedly so excited that they threw $160 in silver coins ($4,400 today) onto the field after
his fourth home run.
</item 37>

<item 38>
2003 World Series
The 2003 World Series was the championship series of Major League Baseball's (MLB) 2003 season. The 99th edition of the World Series, it was a best - of - seven
playoff between the National League (NL) champion Florida Marlins and the American League (AL) champion New York Yankees; the Marlins defeated the heavily
favored Yankees, four games to two. The series was played from October 18 -- 25, 2003. This is the most recent Series in which the losing team outscored the
winning team; the Yankees lost, despite outscoring the Marlins 21 -- 17 in the Series. This was the Marlins' second World Series championship win, having won
their first in 1997. As of 2017, this is the Marlins' last appearance not only in the World Series, but in the postseason at all.
</item 38>

<item 39>
Jackie Robinson
Robinson had an exceptional 10 - year MLB career. He was the recipient of the inaugural MLB Rookie of the Year Award in 1947, was an All - Star for six
consecutive seasons from 1949 through 1954, and won the National League Most Valuable Player Award in 1949 -- the first black player so honored. Robinson played
in six World Series and contributed to the Dodgers' 1955 World Series championship.
</item 39>

<item 40>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 40>

<item 41>
List of milestone home runs by Barry Bonds
In baseball, the home run is one of the most popular aspects of the game. Thus, the career record for home runs is among the most important and respected
records in baseball. The road to this record has been closely followed and each additional home run Bonds hits extends the current record further. On August 7,
2007, Barry Bonds became the major leagues' career home run champion by hitting his 756th career home run, which surpassed Hank Aaron's total. the ball was
caught by Pistolay.
</item 41>

<item 42>
Tom Brady
Over his career, Brady has won two league MVP awards, five Super Bowls, and four Super Bowl MVP Awards. A 12 - time Pro Bowler, Brady has also twice led the NFL
in passing yardage. As of November 2017, he currently owns the third - highest career passer rating (97.9) among quarterbacks with at least 1,500 career passing
attempts. He has thrown for more passing yards and touchdowns than any quarterback in NFL postseason history; he also has won more playoff games than any other
quarterback. As a result of his highly successful career, Brady is rated among the greatest quarterbacks of all time.
</item 42>

<item 43>
Major League Baseball wild card
In Major League Baseball (MLB), the wild - card teams are the two teams in each of the two leagues (American and National) that have qualified for the
postseason despite failing to win their division. Both teams in each league possess the two best winning percentages in their respective league after the three
division winners. The wild card was first instituted in MLB in 1994, with one wild - card team per league advancing to the Division Series in the postseason to
face a division winner. In 2012, the system was modified to add a second wild - card team per league and pit each league's wild - card teams against each other
in a play - in game -- the MLB wild - card game -- the winner of which would then advance to the Division Series and play the team with the best record. This
system ensures that the team with the second - best record in each league, after the three division winners and the team with the first - best record in the
league that is a non-division winner, will also get a postseason berth, even if it is n't a division champion.
</item 43>

<item 44>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 44>

<item 45>
List of WWE Women's Champions
The Fabulous Moolah's first reign is the longest reign, and is officially recognized to be 10,170 days, due to WWE not recognizing title changes between 1956
and 1984 (her first reign's real number is 3,651 days, which is still the longest reign). Moolah technically also has the most reigns at 8, but since the WWE
does not recognize the title changes between 1956 and 1984, Moolah only has 4 reigns and Trish Stratus has the most reigns with 7. Mickie James has the shortest
reign with 1 hour. Wendi Richter is the youngest champion at the age of 22 years and 10 months, and Moolah is the oldest at the age of 76 years and 106 days.
Bertha Faye is the heaviest champion and The Kat is the lightest champion. Chyna is the only undefeated champion. The final champion was Layla, in her first and
only reign.
</item 45>

<item 46>
Winning streak
The longest winning streak in Major League Baseball that does not include a tie is 22 games, achieved by the Cleveland Indians in 2017, which is also the
longest winning streak in the American League. The National League record for consecutive wins without a tie is 21 games, by the 1935 Chicago Cubs.
</item 46>

<item 47>
UConn Huskies women's basketball
UConn owns the two longest winning streaks, any gender, in college basketball history. The longest streak, 111 straight wins, started with a win against
Creighton on November 23, 2014, and ended on March 31, 2017 when a buzzer - beater at the end of the overtime caused a loss in the 2017 NCAA Final Four by
Mississippi State. The second streak counts 90 consecutive wins, including two undefeated seasons (2008 -- 09 and 2009 -- 10), and was delimited by two losses
against Stanford, the first on April 6, 2008 in the National Semifinals of the NCAA Tournament, and the second -- three seasons later -- on December 19, 2010.
</item 47>

<item 48>
Minnesota Vikings
Since the team's first season in 1961, the Vikings have had one of the highest winning percentages in the NFL. As of 2017, they have won at least three games in
every season except in 1962, and are one of only six NFL teams to win at least 15 games in a regular season. The Vikings have won one NFL Championship, in 1969,
before the league's merger with the American Football League (AFL). Since the league merger in 1970, they have qualified for the playoffs 27 times, third-most
in the league. The team has played in Super Bowls IV, VIII, IX, and XI, though failing to win any of them. In addition, they have lost in their last six NFC
Championship Game appearances since 1978. The team currently has 14 members in the Pro Football Hall of Fame.
</item 48>

<item 49>
Batting average
Ty Cobb holds the record for highest career batting average with. 366, 9 points higher than Rogers Hornsby who has the second highest average in history at.
358. The record for lowest career batting average for a player with more than 2,500 at - bats belongs to Bill Bergen, a catcher who played from 1901 to 1911 and
recorded a. 170 average in 3,028 career at - bats. The modern - era record for highest batting average for a season is held by Napoleon Lajoie, who hit. 426 in
1901, the first year of play for the American League. The modern - era record for lowest batting average for a player that qualified for the batting title is
held by Rob Deer, who hit. 179 in 1991. While finishing six plate appearances short of qualifying for the batting title, Adam Dunn of the Chicago White Sox hit.
159 for the 2011 season, twenty points (and 11.2%) lower than the record. The highest batting average for a rookie was. 408 in 1911 by Shoeless Joe Jackson.
</item 49>

<item 50>
Hart Memorial Trophy
Wayne Gretzky won the award a record nine times during his career, eight consecutively. He has been named MVP more times than any other player in the history of
the other three North American major professional leagues (Major League Baseball (MLB), National Basketball Association, and National Football League). Barry
Bonds is second, having won the MVP award seven times in the MLB. Gretzky and his Edmonton Oilers teammate Mark Messier are the only players to win the Hart
Trophy with more than one team.
</item 50>
=== END ITEM id=871f930d88a14eea ===
