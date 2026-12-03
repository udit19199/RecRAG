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

=== ITEM id=2e2278e0c22770a9 ===
Gold sentences and facts:
Sentence 0: Winyah Bay is a coastal estuary that is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River in Georgetown County, in eastern South Carolina. Its name comes from the Winyaw, who used to inhabit the region during the eighteenth century. The historic port city of Georgetown is located on the bay, and the bay generally serves as the terminating point for the Grand Strand.
  Fact 0.0: Winyah Bay is a coastal estuary.
  Fact 0.1: Winyah Bay is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River.
  Fact 0.2: Winyah Bay is in Georgetown County, in eastern South Carolina.
  Fact 0.3: The name Winyah Bay comes from the Winyaw.
  Fact 0.4: The Winyaw used to inhabit the region during the eighteenth century.
  Fact 0.5: The historic port city of Georgetown is located on Winyah Bay.
  Fact 0.6: Winyah Bay generally serves as the terminating point for the Grand Strand.
Sentence 1: El Valle is a stratovolcano in central Panama and is the easternmost volcano along the Central American Volcanic Arc which has been formed by the subduction of the Nazca Plate below Central America. Some time prior to 200,000 years ago, the volcano underwent a huge eruption event that caused the top of the volcano to collapse into the empty magma chamber below forming a large caldera. Several lava domes have developed inside the caldera since the collapse—forming Cerro Pajita, Cerro Gaital and Cerro Caracoral peaks. Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama. But radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
  Fact 1.0: El Valle is a stratovolcano in central Panama.
  Fact 1.1: El Valle is the easternmost volcano along the Central American Volcanic Arc.
  Fact 1.2: The Central American Volcanic Arc has been formed by the subduction of the Nazca Plate below Central America.
  Fact 1.3: Some time prior to 200,000 years ago, El Valle underwent a huge eruption event.
  Fact 1.4: In that eruption, the top of El Valle collapsed into the empty magma chamber below, forming a large caldera.
  Fact 1.5: Several lava domes have developed inside the El Valle caldera since the collapse.
  Fact 1.6: The lava domes inside the El Valle caldera form Cerro Pajita, Cerro Gaital and Cerro Caracoral peaks.
  Fact 1.7: Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama.
  Fact 1.8: Radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
Sentence 2: By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest. Noted canal engineer Ferdinand de Lesseps led an initial attempt by France to build a sea - level canal. Beset by cost overruns due to the severe underestimation of the difficulties in excavating the rugged Panama land, heavy personnel losses in Panama due to tropical diseases, and political corruption in France surrounding the financing of the massive project, the project succeeded in only partially completing the canal.
  Fact 2.0: By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest.
  Fact 2.1: Noted canal engineer Ferdinand de Lesseps led an initial attempt by France to build a sea-level canal.
  Fact 2.2: The France-led canal project was beset by cost overruns.
  Fact 2.3: The cost overruns were due to the severe underestimation of the difficulties in excavating the rugged Panama land.
  Fact 2.4: The France-led canal project suffered heavy personnel losses in Panama due to tropical diseases.
  Fact 2.5: The France-led canal project was affected by political corruption in France surrounding the financing of the massive project.
  Fact 2.6: The France-led canal project succeeded in only partially completing the canal.
Sentence 3: Hobcaw Barony is a tract on a peninsula called Waccamaw Neck between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina. Much of Hobcaw Barony is south of US Highway 17. The land was purchased by the investor, philanthropist, presidential advisor, and South Carolina native Bernard M. Baruch between 1905 and 1907 for a winter hunting retreat. Later, his eldest child, Belle W. Baruch, began purchasing the property from her father beginning in 1936. By 1956, Belle owned Hobcaw Barony entirely. Upon her death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research preserve. The property includes more than 37 historic buildings and structures representative of the eras of both 18th & 19th century rice cultivation and 20th century winter retreats. Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
  Fact 3.0: Hobcaw Barony is a tract on a peninsula called Waccamaw Neck.
  Fact 3.1: Hobcaw Barony lies between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina.
  Fact 3.2: Much of Hobcaw Barony is south of US Highway 17.
  Fact 3.3: The land of Hobcaw Barony was purchased by Bernard M. Baruch between 1905 and 1907 for a winter hunting retreat.
  Fact 3.4: Bernard M. Baruch is an investor, philanthropist, presidential advisor, and South Carolina native.
  Fact 3.5: Belle W. Baruch is the eldest child of Bernard M. Baruch.
  Fact 3.6: Belle W. Baruch began purchasing Hobcaw Barony from her father beginning in 1936.
  Fact 3.7: By 1956, Belle W. Baruch owned Hobcaw Barony entirely.
  Fact 3.8: Upon the death of Belle W. Baruch in 1964, Hobcaw Barony was transferred to the Belle W. Baruch Foundation for a nature and research preserve.
  Fact 3.9: Hobcaw Barony includes more than 37 historic buildings and structures.
  Fact 3.10: The historic buildings and structures of Hobcaw Barony represent the eras of both 18th & 19th century rice cultivation and 20th century winter retreats.
  Fact 3.11: Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.

Retrieved items:
<item 1>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 1>

<item 2>
Panama Canal Zone
Roosevelt was angered by the Colombians' actions, especially when the Colombian Senate made a counteroffer that was more financially advantageous to Colombia. A
Frenchman who had worked on his nation's canal efforts, Philippe Bunau - Varilla, represented Panamanian insurgents; he met with Roosevelt and with Secretary of
State John Hay, who saw to it that his principals received covert support. When the revolution came in November 1903, the United States intervened to protect
the rebels, who succeeded in taking over the province, declaring it independent as the Republic of Panama. Bunau - Varilla was initially the Panamanian
representative in the United States, though he was about to be displaced by actual Panamanians, and hastily negotiated a treaty, giving the United States a zone
20 miles (32 km) wide and full authority to pass laws to govern that zone. The Panama Canal Zone (Canal Zone, or Zone) excluded Panama City and Colón, but
included four offshore islands, and permitted the United States to add to the zone any additional lands needed to carry on canal operations.
</item 2>

<item 3>
El Valle (volcano)
El Valle is a stratovolcano in central Panama and is the easternmost volcano along the Central American Volcanic Arc which has been formed by the subduction of
the Nazca Plate below Central America. Some time prior to 200,000 years ago, the volcano underwent a huge eruption event that caused the top of the volcano to
collapse into the empty magma chamber below forming a large caldera. Several lava domes have developed inside the caldera since the collapse—forming Cerro
Pajita, Cerro Gaital and Cerro Caracoral peaks. Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama. But
radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
</item 3>

<item 4>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is long, and its largest tributary is the Snake River. Its drainage basin is roughly the size of France and extends
into seven US states and a Canadian province. The fourth-largest river in the United States by volume, the Columbia has the greatest flow of any North American
river entering the Pacific.
</item 4>

<item 5>
History of the Panama Canal
By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest. Noted canal engineer Ferdinand de
Lesseps led an initial attempt by France to build a sea - level canal. Beset by cost overruns due to the severe underestimation of the difficulties in
excavating the rugged Panama land, heavy personnel losses in Panama due to tropical diseases, and political corruption in France surrounding the financing of
the massive project, the project succeeded in only partially completing the canal.
</item 5>

<item 6>
Tijuana River
The Arroyo de las Palmas, the main tributary of the Tijuana River, flows out of the mountains to the east into the reservoir behind the Abelardo L. Rodríguez
Dam. Downstream from the Rodríguez Dam, water flows through Tijuana in a concrete channel to the international border; there it continues west through the
Tijuana River Valley for a distance of about nine miles to the estuary and then to the Pacific Ocean.
</item 6>

<item 7>
Francisco de Orellana
Francisco de Orellana (; 1511 – November 1546) was a Spanish explorer and conquistador. He completed the first known navigation of the entire length of the
Amazon River, which initially was named "Rio de Orellana." He also founded the city of Guayaquil in what is now Ecuador.
</item 7>

<item 8>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 8>

<item 9>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is 1,243 miles (2,000 km) long, and its largest tributary is the Snake River. Its drainage basin is roughly the size
of France and extends into seven US states and a Canadian province. The fourth - largest river in the United States by volume, the Columbia has the greatest
flow of any North American river entering the Pacific.
</item 9>

<item 10>
Moche River
The Moche River is one of the rivers of the Pacific Ocean slope, located in the northern coast of Peru, in La Libertad Region. On both sides of this river is
the milenary Moche Valley. The Moche river goes through east to west the metropolitan area of Trujillo and its mouth is located in the Pacific Ocean in the
limits of Moche and Victor Larco both towns of Trujillo city.
</item 10>
=== END ITEM id=2e2278e0c22770a9 ===

=== ITEM id=d9ddea1a7ddf5d5e ===
Gold sentences and facts:
Sentence 0: Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to date.
  Fact 0.0: Infest is the second studio album of the American rock band Papa Roach.
  Fact 0.1: Infest is the major-label debut of Papa Roach.
  Fact 0.2: Infest was released on April 25, 2000 through DreamWorks Records.
  Fact 0.3: Infest became the 20th highest-selling album of 2000 in the United States.
  Fact 0.4: The sound of Infest is nu metal and rap metal.
  Fact 0.5: Many of the songs on Infest contain rapping and hip hop influences.
  Fact 0.6: Infest was certified 3× Platinum in the U.S. on July 18, 2001.
  Fact 0.7: Infest peaked at 5 on the Billboard 200 chart.
  Fact 0.8: Infest earned Papa Roach a Grammy nomination for Best New Artist.
  Fact 0.9: Infest has sold more than seven million copies worldwide.
  Fact 0.10: Infest has sold three million copies in the U.S.
  Fact 0.11: Infest is Papa Roach's best-selling album to date.
Sentence 1: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 1.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 1.1: Papa Roach was formed in 1993.
  Fact 1.2: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix.
  Fact 1.3: The original lineup of Papa Roach consisted of guitarist Jerry Horton.
  Fact 1.4: The original lineup of Papa Roach consisted of drummer Dave Buckner.
  Fact 1.5: The original lineup of Papa Roach consisted of bassist Will James.
  Fact 1.6: The original lineup of Papa Roach consisted of trombonist Ben Luther.
Sentence 2: Tamara Leitner (born July 3, 1972 in San Diego, California) is an investigative TV reporter and former reality television contestant.
  Fact 2.0: Tamara Leitner was born on July 3, 1972 in San Diego, California.
  Fact 2.1: Tamara Leitner is an investigative TV reporter.
  Fact 2.2: Tamara Leitner is a former reality television contestant.
Sentence 3: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 3.0: San Diego had a population of 1,307,402 according to the 2010 census.
  Fact 3.1: San Diego covers a land area of 372.1 square miles (963.7 km2).
  Fact 3.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 3.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 3.4: The urban area of San Diego is the third-largest urban area in California, after the Los Angeles and San Francisco metropolitan areas.
  Fact 3.5: The Los Angeles metropolitan area, the San Francisco metropolitan area and the Riverside–San Bernardino area form the metropolitan areas in California larger than the San Diego metropolitan area.
  Fact 3.6: The metropolitan areas in California larger than the San Diego metropolitan area had a total population of 3,095,313 at the 2010 census.

Retrieved items:
<item 1>
Texas
Houston is the most populous city in Texas and the fourth largest in the U.S., while San Antonio is the second most populous in the state and seventh largest in
the U.S. Dallas -- Fort Worth and Greater Houston are the fourth and fifth largest metropolitan statistical areas in the country, respectively. Other major
cities include Austin, the second most populous state capital in the U.S., and El Paso. Texas is nicknamed ``The Lone Star State ''to signify its former status
as an independent republic, and as a reminder of the state's struggle for independence from Mexico. The`` Lone Star'' can be found on the Texas state flag and
on the Texan state seal. The origin of Texas's name is from the word ``Tejas, ''which means`` friends'' in the Caddo language.
</item 1>

<item 2>
Tom Liner
Tom Liner (born November 27, 1970, in Redwood City, California) is a former U.S. soccer goalkeeper who currently coaches the Foothill College men’s soccer team.
He played two seasons in Major League Soccer with the San Jose Clash as well as in the USISL and lower Austrian divisions.
</item 2>

<item 3>
Tenement (band)
Tenement is a three piece rock band from Appleton, Wisconsin formed in 2006. They are often associated with the American hardcore punk scene. Their recorded
output has been described as everything from "noise pop" to "fuzz punk", while in a live setting they are often known for experimentation, improvisation, and
high-energy performance. The visual art of singer/guitarist Amos Pitsch is associated with most of their records, as well as several records by other notable
punk and hardcore bands. In 2016, they were included in "Rolling Stone's" "10 Great Modern Punk Bands".
</item 3>

<item 4>
Chihuahua (state)
The state has one city with a population exceeding one million: Ciudad Juárez. Ciudad Juárez is ranked eighth most populous city in the country and Chihuahua
City was ranked 16th most populous in Mexico. Chihuahua (along with Baja California) is the only state in Mexico to have two cities ranked in the top 20 most
populated. El Paso and Ciudad Juárez comprise one of the largest binational metropolitan areas in the world with a combined population of 2.4 million. In fact,
Ciudad Juárez is one of the fastest growing cities in the world in spite of the fact that it is "the most violent zone in the world outside of declared war
zones". For instance, a few years ago the Federal Reserve Bank of Dallas published that in Ciudad Juárez "the average annual growth over the 10-year period
1990–2000 was 5.3 percent. Juárez experienced much higher population growth than the state of Chihuahua and than Mexico as a whole".
</item 4>

<item 5>
State fair
The largest attendance at a state fair in the USA is in Texas attracting an estimated 2,000,000 people annually. The largest average per day attendance is at
the Minnesota State Fair averaging just under 200,000 people per day.
</item 5>

<item 6>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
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
Weber City, Virginia
Weber City is an incorporated town in Scott County, Virginia, United States. The population was 1,327 at the 2010 census. It is part of the Kingsport–Bristol
(TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as
the "Tri-Cities" region.
</item 8>

<item 9>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 9>

<item 10>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 10>

<item 11>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 11>

<item 12>
Life Happened
Life Happened is the second studio album by American country music artist Tammy Cochran. It was released in 2002 by Epic Records and peaked at #11 on the
"Billboard" Top Country Albums chart. The album includes the singles "Life Happened," "Love Won't Let Me" and "What Kind of Woman Would I Be."
</item 12>

<item 13>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 13>

<item 14>
Tammy Leitner
Tamara Leitner (born July 3, 1972 in San Diego, California) is an investigative TV reporter and former reality television contestant.
</item 14>

<item 15>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 15>

<item 16>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 16>

<item 17>
Fresno, California
The population of Fresno grew from a 1960 census population of 134,000 to a 2000 census population of 428,000. With a census - estimated 2017 population of
527,438, Fresno is the fifth-most populous city in California, the most populous city in the Central Valley, the most populous inland city in California, and
the 34th-most populous city in the nation.
</item 17>

<item 18>
Tom Flannery
Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of
the most gifted songwriters to emerge at the turn of the century."
</item 18>

<item 19>
GETEC Arena
The GETEC Arena (until 2011: ""Bördelandhalle"") is an indoor sporting arena located in Magdeburg, Germany. The maximum capacity of the arena is 8,071 people
for handball games and 8,820 for boxing matches. It is the current home to SC Magdeburg's Handball-Bundesliga team.
</item 19>

<item 20>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 20>
=== END ITEM id=d9ddea1a7ddf5d5e ===

=== ITEM id=c5e41930228db99c ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions.
  Fact 0.1: The four former regions of modern-day Saudi Arabia were Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.2: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.3: Ibn Saud united the four regions into a single state.
  Fact 0.4: Ibn Saud united the four regions through a series of conquests beginning in 1902.
  Fact 0.5: Ibn Saud's conquests began in 1902 with the capture of Riyadh.
  Fact 0.6: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 0.7: Saudi Arabia has since been an absolute monarchy.
  Fact 0.8: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.9: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 0.10: The global spread of Wahhabism is largely financed by the oil and gas trade.
  Fact 0.11: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 0.12: 'The Land of the Two Holy Mosques' refers to Al-Masjid al-Haram in Mecca and Al-Masjid an-Nabawi in Medina.
  Fact 0.13: Mecca and Medina are the two holiest places in Islam.
  Fact 0.14: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 0.15: As of 2013, 20 million of Saudi Arabia's population were Saudi nationals.
  Fact 0.16: As of 2013, 8 million of Saudi Arabia's population were foreigners.
  Fact 0.17: As of 2017, Saudi Arabia's population is 33 million.
  Fact 0.18: The state's official language is Arabic.
Sentence 1: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 1.0: Israel is a sovereign country in the Middle East.
  Fact 1.1: Israel is on the southeastern shore of the Mediterranean Sea.
  Fact 1.2: Israel is on the northern shore of the Red Sea.
  Fact 1.3: Israel has land borders with Lebanon to the north.
  Fact 1.4: Israel has a land border with Syria to the northeast.
  Fact 1.5: Israel has a land border with Jordan on the east.
  Fact 1.6: Israel has land borders with the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 1.7: Israel has a land border with Egypt to the southwest.
  Fact 1.8: Israel contains geographically diverse features within its relatively small area.
  Fact 1.9: Israel's economy and technology center is Tel Aviv.
  Fact 1.10: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 1.11: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 1.12: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 1.13: In 2017, 74.7% of Israel's population was Jewish.
  Fact 1.14: In 2017, 20.8% of Israel's population was Arab.
  Fact 1.15: In 2017, 4.5% of Israel's population was of other backgrounds.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 2.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 2.4: Saudi Arabia's extensive coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 2.6: Most of Saudi Arabia's boundaries with the United Arab Emirates, Oman, and the Republic of Yemen are undefined.
  Fact 2.7: The exact size of Saudi Arabia remains unknown.
  Fact 2.8: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.9: The Saudi government estimate of the country's area is 2,217,949 square kilometres.
  Fact 2.10: Other reputable estimates of Saudi Arabia's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 2.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 2.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict between the Persian Gulf neighbors.
  Fact 3.0: Bradley Peniston says the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer.
  Fact 3.1: The ceasefire ended the eight-year conflict between Iran and Iraq.
  Fact 3.2: Iran and Iraq are Persian Gulf neighbors.

Retrieved items:
<item 1>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 1>

<item 2>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 2>

<item 3>
1948 Arab–Israeli War
On 15 May 1948, the ongoing civil war transformed into an inter-state conflict between Israel and the Arab states, following the Israeli Declaration of
Independence the previous day. A combined invasion by Egypt, Jordan and Syria, together with expeditionary forces from Iraq, entered Palestine -- Jordan having
declared privately to Yishuv emissaries on 2 May that it would abide by a decision not to attack the Jewish state. The invading forces took control of the Arab
areas and immediately attacked Israeli forces and several Jewish settlements. The 10 months of fighting, interrupted by several truce periods, took place mostly
on the former territory of the British Mandate and for a short time also in the Sinai Peninsula and southern Lebanon.
</item 3>

<item 4>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 4>

<item 5>
Israel
On 11 March 1978, a PLO guerilla raid from Lebanon led to the Coastal Road Massacre. Israel responded by launching an invasion of southern Lebanon to destroy
the PLO bases south of the Litani River. Most PLO fighters withdrew, but Israel was able to secure southern Lebanon until a UN force and the Lebanese army could
take over. The PLO soon resumed its policy of attacks against Israel. In the next few years, the PLO infiltrated the south and kept up a sporadic shelling
across the border. Israel carried out numerous retaliatory attacks by air and on the ground.
</item 5>

<item 6>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 6>

<item 7>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 7>

<item 8>
Israel
The following day, the armies of four Arab countries—Egypt, Syria, Transjordan and Iraq—entered what had been British Mandatory Palestine, launching the 1948
Arab–Israeli War; Contingents from Yemen, Morocco, Saudi Arabia and Sudan joined the war. The apparent purpose of the invasion was to prevent the establishment
of the Jewish state at inception, and some Arab leaders talked about driving the Jews into the sea. According to Benny Morris, Jews felt that the invading Arab
armies aimed to slaughter the Jews. The Arab league stated that the invasion was to restore law and order and to prevent further bloodshed.
</item 8>

<item 9>
Sar-El
The association was founded in spring 1983 by Yehuda Meir Indor and Cantors. Aharon Davidi, an Israeli general, was invited to be the first director of the
organisation. Most of the volunteers arrived in Israel as part of the organization from the United States and from France. Volunteers are employed in a few
weeks the IDF workshops – usually related jobs in maintenance and Logistics. Most volunteers from the US come in groups organized by a US-based non-profit
organization Volunteers for Israel. However, Sar-El had 881 volunteers from the United States in 2015.
</item 9>

<item 10>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 10>
=== END ITEM id=c5e41930228db99c ===

=== ITEM id=f453a1121e92daae ===
Gold sentences and facts:
Sentence 0: WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
  Fact 0.0: WIZE (1340 AM), branded WIZE AM 1340, is a commercial radio station in Springfield, Ohio.
  Fact 0.1: WIZE is owned by iHeartMedia, Inc. as part of its Dayton cluster.
  Fact 0.2: WIZE's main format is classic country targeted towards Springfield.
  Fact 0.3: WIZE's transmitter is located in Springfield.
  Fact 0.4: WIZE's former studios are located in Springfield.
Sentence 1: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 1.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 1.1: The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 1.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 1.3: The first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 1.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 1.5: Settlers from Kentucky, Virginia, and as far as North Carolina came to the city.
  Fact 1.6: By 1832, Senator Calhoun had fallen out of the favor with the public.
  Fact 1.7: By 1832, the town renamed itself Springfield after Springfield, Massachusetts.
  Fact 1.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley, known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 1.9: Springfield, Massachusetts had built itself up from frontier outpost to national power through ingenuity, an example that the newly named Springfield, Illinois, sought to emulate.
  Fact 1.10: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 1.11: Kaskaskia continued as the capital of the Illinois Territory through statehood in 1818 and through the first year as a state in 1819.
  Fact 1.12: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 1.13: Springfield became the third and current capital of Illinois in 1839.
  Fact 1.14: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 1.15: Abraham Lincoln's associates were nicknamed the 'Long Nine' for their combined height of 54 feet (16 m).
Sentence 2: Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
  Fact 2.0: Stoney Creek Township is one of eleven townships in Randolph County, Indiana.
  Fact 2.1: As of the 2010 census, Stoney Creek Township's population was 990.
  Fact 2.2: As of the 2010 census, Stoney Creek Township contained 425 housing units.
Sentence 3: Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's first capital.
  Fact 3.0: The county's motto is 'Where Illinois Began.'
  Fact 3.1: The county's motto is owing to its role in the state's history.
  Fact 3.2: The county contains the historically important village of Kaskaskia.
  Fact 3.3: Kaskaskia is Illinois's first capital.

Retrieved items:
<item 1>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 1>

<item 2>
Stoney Creek Township, Randolph County, Indiana
Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
</item 2>

<item 3>
St. John's, Newfoundland and Labrador
St. John's served as the capital city of the Colony of Newfoundland and the Dominion of Newfoundland before Newfoundland became Canada's tenth province in 1949.
The city now serves as the capital of Newfoundland and Labrador, therefore the provincial legislature is located in the city. The Confederation Building,
located on Confederation Hill, is home to the House of Assembly along with the offices for the Members of the House of Assembly (MHAs) and Ministers. The city
is represented by ten MHAs, four who are members of the governing Progressive Conservative Party, three that belong to the New Democratic Party (NDP), and three
that belong to the Liberal Party. Lorraine Michael, leader of the NDP since 2006, represents the district of Signal Hill-Quidi Vidi.
</item 3>

<item 4>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 4>

<item 5>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 5>

<item 6>
WRVF
WRVF (101.5 FM, "101.5 The River") is an American adult contemporary music formatted radio station in Toledo, Ohio, owned by iHeartMedia, Inc. (formerly Clear
Channel Communications). The station boasts a signal that covers most of northwestern Ohio and southeastern Michigan and can be heard well in parts of the
Detroit area. The station is audible as far north as Sterling Heights, Michigan, as far east as Sandusky, Ohio, westward almost to the Indiana state line, and
almost as far south as Lima, Ohio. The 101.5 frequency has featured some form of soft music format for decades, evolving from easy listening into mainstream AC.
</item 6>

<item 7>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 7>

<item 8>
CJXY-FM
CJXY-FM is a Canadian radio station, broadcasting at 107.9 FM and serving the Hamilton, Ontario market, licensed to the nearby city of Burlington. The station
broadcasts an active rock format as "Y108". CJXY's studios are located on Main Street West (next to Highway 403) in Hamilton, while its transmitter is located
atop the Niagara Escarpment near Burlington.
</item 8>

<item 9>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 9>

<item 10>
Stoney Creek Township, Henry County, Indiana
Stoney Creek Township is one of thirteen townships in Henry County, Indiana, United States. As of the 2010 census, its population was 817 and it contained 348
housing units.
</item 10>
=== END ITEM id=f453a1121e92daae ===

=== ITEM id=940ea6b53b79951f ===
Gold sentences and facts:
Sentence 0: Ashkenazi Jews represent the bulk of modern Jewry, with at least 70% of Jews worldwide (and up to 90% prior to World War II and the Holocaust). As a result of their emigration from Europe, Ashkenazim also represent the overwhelming majority of Jews in the New World continents, in countries such as the United States, Canada, Argentina, Australia, and Brazil. In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim. Only in Israel is the Jewish population representative of all groups, a melting pot independent of each group's proportion within the overall world Jewish population.
  Fact 0.0: Ashkenazi Jews represent the bulk of modern Jewry.
  Fact 0.1: Ashkenazi Jews represent at least 70% of Jews worldwide.
  Fact 0.2: Ashkenazi Jews represented up to 90% of Jews worldwide prior to World War II and the Holocaust.
  Fact 0.3: Ashkenazim represent the overwhelming majority of Jews in the New World continents as a result of their emigration from Europe.
  Fact 0.4: Ashkenazim represent the overwhelming majority of Jews in the United States, Canada, Argentina, Australia, and Brazil.
  Fact 0.5: In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim.
  Fact 0.6: Only in Israel is the Jewish population representative of all groups.
  Fact 0.7: Israel's Jewish population is a melting pot independent of each group's proportion within the overall world Jewish population.
Sentence 1: A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated "Two major groups were identified by principal component, phylogenetic, and identity by descent (IBD) analysis: Middle Eastern Jews and European/Syrian Jews. The IBD segment sharing and the proximity of European Jews to each other and to southern European populations suggested similar origins for European Jewry and refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to the formation of Ashkenazi Jewry", as both groups – the Middle Eastern Jews and European/Syrian Jews – shared common ancestors in the Middle East about 2500 years ago. The study examines genetic markers spread across the entire genome and shows that the Jewish groups (Ashkenazi and non Ashkenazi) share large swaths of DNA, indicating close relationships and that each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its own genetic signature but is more closely related to the other Jewish groups than to their fellow non-Jewish countrymen. Atzmon's team found that the SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than non-Jews. Results of the analysis also tally with biblical accounts of the fate of the Jews. The study also found that with respect to non-Jewish European groups, the population most closely related to Ashkenazi Jews are modern-day Italians. The study speculated that the genetic-similarity between Ashkenazi Jews and Italians may be due to inter-marriage and conversions in the time of the Roman Empire. It was also found that any two Ashkenazi Jewish participants in the study shared about as much DNA as fourth or fifth cousins.
  Fact 1.0: A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated that two major groups were identified by principal component, phylogenetic, and identity by descent (IBD) analysis: Middle Eastern Jews and European/Syrian Jews.
  Fact 1.1: The study stated that the IBD segment sharing and the proximity of European Jews to each other and to southern European populations suggested similar origins for European Jewry.
  Fact 1.2: The study stated that the IBD analysis refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to the formation of Ashkenazi Jewry.
  Fact 1.3: The study stated that Middle Eastern Jews and European/Syrian Jews shared common ancestors in the Middle East about 2500 years ago.
  Fact 1.4: The study examines genetic markers spread across the entire genome.
  Fact 1.5: The study shows that the Jewish groups (Ashkenazi and non-Ashkenazi) share large swaths of DNA, indicating close relationships.
  Fact 1.6: Each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its own genetic signature.
  Fact 1.7: Each of the Jewish groups in the study is more closely related to the other Jewish groups than to its fellow non-Jewish countrymen.
  Fact 1.8: The study found that SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than non-Jews.
  Fact 1.9: Results of the analysis tally with biblical accounts of the fate of the Jews.
  Fact 1.10: With respect to non-Jewish European groups, the population most closely related to Ashkenazi Jews is modern-day Italians.
  Fact 1.11: The study speculated that the genetic similarity between Ashkenazi Jews and Italians may be due to inter-marriage and conversions in the time of the Roman Empire.
  Fact 1.12: Any two Ashkenazi Jewish participants in the study shared about as much DNA as fourth or fifth cousins.

Retrieved items:
<item 1>
Ashkenazi Jews
In the generations after emigration from the west, Jewish communities in places like Poland, Russia, and Belarus enjoyed a comparatively stable socio-political
environment. A thriving publishing industry and the printing of hundreds of biblical commentaries precipitated the development of the Hasidic movement as well
as major Jewish academic centers. After two centuries of comparative tolerance in the new nations, massive westward emigration occurred in the 19th and 20th
centuries in response to pogroms in the east and the economic opportunities offered in other parts of the world. Ashkenazi Jews have made up the majority of the
American Jewish community since 1750.
</item 1>

<item 2>
Ashkenazi Jews
Before 2006, geneticists had largely attributed the ethnogenesis of most of the world's Jewish populations, including Ashkenazi Jews, to Israelite Jewish male
migrants from the Middle East and "the women from each local population whom they took as wives and converted to Judaism." Thus, in 2002, in line with this
model of origin, David Goldstein, now of Duke University, reported that unlike male Ashkenazi lineages, the female lineages in Ashkenazi Jewish communities "did
not seem to be Middle Eastern", and that each community had its own genetic pattern and even that "in some cases the mitochondrial DNA was closely related to
that of the host community." In his view this suggested "that Jewish men had arrived from the Middle East, taken wives from the host population and converted
them to Judaism, after which there was no further intermarriage with non-Jews."
</item 2>

<item 3>
Ashkenazi Jews
Bray et al. therefore postulate that these results reflect not the population antiquity but a history of mixing between genetically distinct populations in
Europe. However, it's possible that the relaxation of marriage prescription in the ancestors of Ashkenazim that drove their heterozygosity up, while the
maintenance of the FBD rule in native Middle Easterners have been keeping their heterozygosity values in check. Ashkenazim distinctiveness as found in the Bray
et al. study, therefore, may come from their ethnic endogamy (ethnic inbreeding), which allowed them to "mine" their ancestral gene pool in the context of
relative reproductive isolation from European neighbors, and not from clan endogamy (clan inbreeding). Consequently, their higher diversity compared to Middle
Easterners stems from the latter's marriage practices, not necessarily from the former's admixture with Europeans.
</item 3>

<item 4>
Ashkenazi Jews
In an ethnic sense, an Ashkenazi Jew is one whose ancestry can be traced to the Jews who settled in Central Europe. For roughly a thousand years, the Ashkenazim
were a reproductively isolated population in Europe, despite living in many countries, with little inflow or outflow from migration, conversion, or
intermarriage with other groups, including other Jews. Human geneticists have argued that genetic variations have been identified that show high frequencies
among Ashkenazi Jews, but not in the general European population, be they for patrilineal markers (Y-chromosome haplotypes) and for matrilineal markers
(mitotypes). However, a 2013 study of Ashkenazi mitochondrial DNA, from the University of Huddersfield in England, suggests that at least 80 percent of the
Ashkenazi maternal lineages derive from the assimilation of mtDNAs indigenous to Europe, probably as a consequence of conversion. Since the middle of the 20th
century, many Ashkenazi Jews have intermarried, both with members of other Jewish communities and with people of other nations and faiths.
</item 4>

<item 5>
Jews
Subsequent studies carried out by Feder et al. confirmed the large portion of non-local maternal origin among Ashkenazi Jews. Reflecting on their findings
related to the maternal origin of Ashkenazi Jews, the authors conclude "Clearly, the differences between Jews and non-Jews are far larger than those observed
among the Jewish communities. Hence, differences between the Jewish communities can be overlooked when non-Jews are included in the comparisons."
</item 5>

<item 6>
Ashkenazi Jews
A 2001 study by Nebel et al. showed that both Ashkenazi and Sephardic Jewish populations share the same overall paternal Near Eastern ancestries. In comparison
with data available from other relevant populations in the region, Jews were found to be more closely related to groups in the north of the Fertile Crescent.
The authors also report on Eu 19 (R1a) chromosomes, which are very frequent in Central and Eastern Europeans (54%–60%) at elevated frequency (12.7%) in
Ashkenazi Jews. They hypothesized that the differences among Ashkenazim Jews could reflect low-level gene flow from surrounding European populations and/or
genetic drift during isolation. A later 2005 study by Nebel et al., found a similar level of 11.5% of male Ashkenazim belonging to R1a1a (M17+), the dominant
Y-chromosome haplogroup in Central and Eastern Europeans.
</item 6>

<item 7>
Jews
Ashkenazi Jews represent the bulk of modern Jewry, with at least 70% of Jews worldwide (and up to 90% prior to World War II and the Holocaust). As a result of
their emigration from Europe, Ashkenazim also represent the overwhelming majority of Jews in the New World continents, in countries such as the United States,
Canada, Argentina, Australia, and Brazil. In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim. Only in Israel
is the Jewish population representative of all groups, a melting pot independent of each group's proportion within the overall world Jewish population.
</item 7>

<item 8>
Ashkenazi Jews
A study of haplotypes of the Y-chromosome, published in 2000, addressed the paternal origins of Ashkenazi Jews. Hammer et al. found that the Y-chromosome of
Ashkenazi and Sephardic Jews contained mutations that are also common among Middle Eastern peoples, but uncommon in the general European population. This
suggested that the male ancestors of the Ashkenazi Jews could be traced mostly to the Middle East. The proportion of male genetic admixture in Ashkenazi Jews
amounts to less than 0.5% per generation over an estimated 80 generations, with "relatively minor contribution of European Y chromosomes to the Ashkenazim," and
a total admixture estimate "very similar to Motulsky's average estimate of 12.5%." This supported the finding that "Diaspora Jews from Europe, Northwest Africa,
and the Near East resemble each other more closely than they resemble their non-Jewish neighbors." "Past research found that 50–80 percent of DNA from the
Ashkenazi Y chromosome, which is used to trace the male lineage, originated in the Near East," Richards said.
</item 8>

<item 9>
Jews
Genetic studies on Jews show that most Jews worldwide bear a common genetic heritage which originates in the Middle East, and that they bear their strongest
resemblance to the peoples of the Fertile Crescent. The genetic composition of different Jewish groups shows that Jews share a common genetic pool dating back
4,000 years, as a marker of their common ancestral origin. Despite their long-term separation and beside their shared genetic origin, Jews also maintained a
common culture, tradition, and language.
</item 9>

<item 10>
Jews
Judaism shares some of the characteristics of a nation, an ethnicity, a religion, and a culture, making the definition of who is a Jew vary slightly depending
on whether a religious or national approach to identity is used. Generally, in modern secular usage Jews include three groups: people who were born to a Jewish
family regardless of whether or not they follow the religion, those who have some Jewish ancestral background or lineage (sometimes including those who do not
have strictly matrilineal descent), and people without any Jewish ancestral background or lineage who have formally converted to Judaism and therefore are
followers of the religion.
</item 10>

<item 11>
Ashkenazi Jews
The genome-wide genetic study carried out in 2010 by Behar et al. examined the genetic relationships among all major Jewish groups, including Ashkenazim, as
well as the genetic relationship between these Jewish groups and non-Jewish ethnic populations. The study found that contemporary Jews (excluding Indian and
Ethiopian Jews) have a close genetic relationship with people from the Levant. The authors explained that "the most parsimonious explanation for these
observations is a common genetic origin, which is consistent with an historical formulation of the Jewish people as descending from ancient Hebrew and Israelite
residents of the Levant".
</item 11>

<item 12>
Ashkenazi Jews
Atzmon's team found that the SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than
non-Jews. Results of the analysis also tally with biblical accounts of the fate of the Jews. The study also found that with respect to non-Jewish European
groups, the population most closely related to Ashkenazi Jews are modern-day Italians. The study speculated that the genetic-similarity between Ashkenazi Jews
and Italians may be due to inter-marriage and conversions in the time of the Roman Empire. It was also found that any two Ashkenazi Jewish participants in the
study shared about as much DNA as fourth or fifth cousins.
</item 12>

<item 13>
Ashkenazi Jews
A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated "Two major groups were identified by principal component, phylogenetic, and identity by descent
(IBD) analysis: Middle Eastern Jews and European/Syrian Jews. The IBD segment sharing and the proximity of European Jews to each other and to southern European
populations suggested similar origins for European Jewry and refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to
the formation of Ashkenazi Jewry", as both groups – the Middle Eastern Jews and European/Syrian Jews – shared common ancestors in the Middle East about 2500
years ago. The study examines genetic markers spread across the entire genome and shows that the Jewish groups (Ashkenazi and non Ashkenazi) share large swaths
of DNA, indicating close relationships and that each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its
own genetic signature but is more closely related to the other Jewish groups than to their fellow non-Jewish countrymen.
</item 13>

<item 14>
Ashkenazi Jews
A 2010 study by Bray et al., using SNP microarray techniques and linkage analysis found that when assuming Druze and Palestinian Arab populations to represent
the reference to world Jewry ancestor genome, between 35 to 55 percent of the modern Ashkenazi genome can possibly be of European origin, and that European
"admixture is considerably higher than previous estimates by studies that used the Y chromosome" with this reference point. Assuming this reference point the
linkage disequilibrium in the Ashkenazi Jewish population was interpreted as "matches signs of interbreeding or 'admixture' between Middle Eastern and European
populations". On the Bray et al. tree, Ashkenazi Jews were found to be a genetically more divergent population than Russians, Orcadians, French, Basques,
Italians, Sardinians and Tuscans. The study also observed that Ashkenazim are more diverse than their Middle Eastern relatives, which was counterintuitive
because Ashkenazim are supposed to be a subset, not a superset, of their assumed geographical source population. Bray et al.
</item 14>

<item 15>
Israel
The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
</item 15>

<item 16>
Ashkenazi Jews
A 2006 study found Ashkenazi Jews to be a clear, homogeneous genetic subgroup. Strikingly, regardless of the place of origin, Ashkenazi Jews can be grouped in
the same genetic cohort – that is, regardless of whether an Ashkenazi Jew's ancestors came from Poland, Russia, Hungary, Lithuania, or any other place with a
historical Jewish population, they belong to the same ethnic group. The research demonstrates the endogamy of the Jewish population in Europe and lends further
credence to the idea of Ashkenazi Jews as an ethnic group. Moreover, though intermarriage among Jews of Ashkenazi descent has become increasingly common, many
Haredi Jews, particularly members of Hasidic or Hareidi sects, continue to marry exclusively fellow Ashkenazi Jews. This trend keeps Ashkenazi genes prevalent
and also helps researchers further study the genes of Ashkenazi Jews with relative ease. It is noteworthy that these Haredi Jews often have extremely large
families.
</item 16>

<item 17>
Jews
Y DNA studies tend to imply a small number of founders in an old population whose members parted and followed different migration paths. In most Jewish
populations, these male line ancestors appear to have been mainly Middle Eastern. For example, Ashkenazi Jews share more common paternal lineages with other
Jewish and Middle Eastern groups than with non-Jewish populations in areas where Jews lived in Eastern Europe, Germany and the French Rhine Valley. This is
consistent with Jewish traditions in placing most Jewish paternal origins in the region of the Middle East. Conversely, the maternal lineages of Jewish
populations, studied by looking at mitochondrial DNA, are generally more heterogeneous. Scholars such as Harry Ostrer and Raphael Falk believe this indicates
that many Jewish males found new mates from European and other communities in the places where they migrated in the diaspora after fleeing ancient Israel. In
contrast, Behar has found evidence that about 40% of Ashkenazi Jews originate maternally from just four female founders, who were of Middle Eastern origin. The
populations of Sephardi and Mizrahi Jewish communities "showed no evidence for a narrow founder effect." Subsequent studies carried out by Feder et al.
</item 17>

<item 18>
Ashkenazi Jews
A 2013 trans-genome study carried out by 30 geneticists, from 13 universities and academies, from 9 countries, assembling the largest data set available to
date, for assessment of Ashkenazi Jewish genetic origins found no evidence of Khazar origin among Ashkenazi Jews. "Thus, analysis of Ashkenazi Jews together
with a large sample from the region of the Khazar Khaganate corroborates the earlier results that Ashkenazi Jews derive their ancestry primarily from
populations of the Middle East and Europe, that they possess considerable shared ancestry with other Jewish populations, and that there is no indication of a
significant genetic contribution either from within or from north of the Caucasus region", the authors concluded.
</item 18>

<item 19>
Ashkenazi Jews
It is estimated that in the 11th century Ashkenazi Jews composed only three percent of the world's Jewish population, while at their peak in 1931 they accounted
for 92 percent of the world's Jews. Immediately prior to the Holocaust, the number of Jews in the world stood at approximately 16.7 million. Statistical figures
vary for the contemporary demography of Ashkenazi Jews, oscillating between 10 million and 11.2 million. Sergio DellaPergola in a rough calculation of Sephardic
and Mizrahi Jews, implies that Ashkenazi make up less than 74% of Jews worldwide. Other estimates place Ashkenazi Jews as making up about 75% of Jews worldwide.
</item 19>

<item 20>
Race (human categorization)
Abu el-Haj argues that genomics and the mapping of lineages and clusters liberates "the new racial science from the older one by disentangling ancestry from
culture and capacity."[citation needed] As an example, she refers to recent work by Hammer et al., which aimed to test the claim that present-day Jews are more
closely related to one another than to neighbouring non-Jewish populations. Hammer et al. found that the degree of genetic similarity among Jews shifted
depending on the locus investigated, and suggested that this was the result of natural selection acting on particular loci. They focused on the non-recombining
Y-chromosome to "circumvent some of the complications associated with selection".
</item 20>
=== END ITEM id=940ea6b53b79951f ===

=== ITEM id=4cbcd18f2d0a60c6 ===
Gold sentences and facts:
Sentence 0: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 0.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 0.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 0.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8.
  Fact 0.3: The Boston Red Sox' 8 World Series wins include the first World Series.
  Fact 0.4: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 0.5: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 0.6: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 18 World Series and won 6.
  Fact 0.7: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.
Sentence 1: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 1.0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx.
  Fact 1.1: The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 1.2: The Yankees are one of two major league clubs based in New York City.
  Fact 1.3: The other major league club based in New York City is the National League's New York Mets.
  Fact 1.4: In the season, the club began play in the AL as the Baltimore Orioles.
  Fact 1.5: The Baltimore Orioles of that era had no relation to the modern Baltimore Orioles.
  Fact 1.6: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 1.7: Frank Farrell and Bill Devery moved the franchise to New York City.
  Fact 1.8: Frank Farrell and Bill Devery renamed the club the New York Highlanders.
  Fact 1.9: The New York Highlanders were officially renamed the Yankees.
Sentence 2: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 2.0: MVP voting takes place before the postseason.
  Fact 2.1: MVP results are not announced until after the World Series.
  Fact 2.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 2.3: The BBWAA reduced the number of polled writers to two per league city in 1961.
  Fact 2.4: The BBWAA does not offer a clear-cut definition of what 'most valuable' means.
  Fact 2.5: The BBWAA leaves the judgment of what 'most valuable' means to the individual voters.
Sentence 3: Ty Cobb holds the record for highest career batting average with. 366, 9 points higher than Rogers Hornsby who has the second highest average in history at. 358. The record for lowest career batting average for a player with more than 2,500 at - bats belongs to Bill Bergen, a catcher who played from 1901 to 1911 and recorded a. 170 average in 3,028 career at - bats. The modern - era record for highest batting average for a season is held by Napoleon Lajoie, who hit. 426 in 1901, the first year of play for the American League. The modern - era record for lowest batting average for a player that qualified for the batting title is held by Rob Deer, who hit. 179 in 1991. While finishing six plate appearances short of qualifying for the batting title, Adam Dunn of the Chicago White Sox hit. 159 for the 2011 season, twenty points (and 11.2%) lower than the record. The highest batting average for a rookie was. 408 in 1911 by Shoeless Joe Jackson.
  Fact 3.0: Ty Cobb holds the record for highest career batting average, at .366.
  Fact 3.1: Ty Cobb's career batting average is 9 points higher than Rogers Hornsby's.
  Fact 3.2: Rogers Hornsby has the second highest career batting average in history, at .358.
  Fact 3.3: Bill Bergen holds the record for lowest career batting average for a player with more than 2,500 at-bats.
  Fact 3.4: Bill Bergen was a catcher who played from 1901 to 1911.
  Fact 3.5: Bill Bergen recorded a .170 average in 3,028 career at-bats.
  Fact 3.6: Napoleon Lajoie holds the modern-era record for highest batting average for a season, hitting .426 in 1901.
  Fact 3.7: 1901 was the first year of play for the American League.
  Fact 3.8: Rob Deer holds the modern-era record for lowest batting average for a player who qualified for the batting title, hitting .179 in 1991.
  Fact 3.9: Adam Dunn of the Chicago White Sox finished six plate appearances short of qualifying for the batting title.
  Fact 3.10: Adam Dunn hit .159 for the 2011 season.
  Fact 3.11: Adam Dunn's .159 was twenty points (and 11.2%) lower than the record.
  Fact 3.12: The highest batting average for a rookie was .408, set in 1911 by Shoeless Joe Jackson.

Retrieved items:
<item 1>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 1>

<item 2>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 2>

<item 3>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 3>

<item 4>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 4>

<item 5>
Batting average
Ty Cobb holds the record for highest career batting average with. 366, 9 points higher than Rogers Hornsby who has the second highest average in history at.
358. The record for lowest career batting average for a player with more than 2,500 at - bats belongs to Bill Bergen, a catcher who played from 1901 to 1911 and
recorded a. 170 average in 3,028 career at - bats. The modern - era record for highest batting average for a season is held by Napoleon Lajoie, who hit. 426 in
1901, the first year of play for the American League. The modern - era record for lowest batting average for a player that qualified for the batting title is
held by Rob Deer, who hit. 179 in 1991. While finishing six plate appearances short of qualifying for the batting title, Adam Dunn of the Chicago White Sox hit.
159 for the 2011 season, twenty points (and 11.2%) lower than the record. The highest batting average for a rookie was. 408 in 1911 by Shoeless Joe Jackson.
</item 5>

<item 6>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 6>

<item 7>
Major League Baseball
Major League Baseball (MLB) is a professional baseball organization, the oldest of the four major professional sports leagues in the United States and Canada. A
total of 30 teams play in the National League (NL) and American League (AL), with 15 teams in each league. The NL and AL operated as separate legal entities
from 1876 and 1901 respectively. After cooperating but remaining legally separate entities since 1903, the leagues merged into a single organization led by the
Commissioner of Baseball in 2000. The organization also oversees Minor League Baseball, which comprises about 240 teams affiliated with the Major League clubs.
With the World Baseball Softball Confederation, MLB manages the international World Baseball Classic tournament.
</item 7>

<item 8>
Willie Mays
Mays won two National League (NL) Most Valuable Player (MVP) awards, ended his career with 660 home runs - third at the time of his retirement and currently
fifth all - time - and won a record - tying 12 Gold Glove awards beginning in 1957, when the award was introduced.
</item 8>

<item 9>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 9>

<item 10>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 10>
=== END ITEM id=4cbcd18f2d0a60c6 ===
