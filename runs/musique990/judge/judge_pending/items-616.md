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

=== ITEM id=ca671933083f1d2e ===
Gold sentences and facts:
Sentence 0: Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi (97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
  Fact 0.0: Tucson is a city and the county seat of Pima County, Arizona, United States.
  Fact 0.1: Tucson is home to the University of Arizona.
  Fact 0.2: The 2010 United States Census put the population of Tucson at 520,116.
  Fact 0.3: The 2013 estimated population of the entire Tucson metropolitan statistical area was 996,544.
  Fact 0.4: The Tucson metropolitan statistical area forms part of the larger Tucson-Nogales combined statistical area.
  Fact 0.5: The Tucson-Nogales combined statistical area had a total population of 980,263 as of the 2010 Census.
  Fact 0.6: Tucson is the second-largest populated city in Arizona, behind Phoenix.
  Fact 0.7: Phoenix and Tucson both anchor the Arizona Sun Corridor.
  Fact 0.8: Tucson is located 108 miles (174 km) southeast of Phoenix.
  Fact 0.9: Tucson is located 60 mi (97 km) north of the U.S.-Mexico border.
  Fact 0.10: Tucson is the 33rd largest city in the United States.
  Fact 0.11: Tucson is the 59th largest metropolitan area in the United States.
  Fact 0.12: Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems.
  Fact 0.13: Tucson has the nickname Optics Valley.
Sentence 1: The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010 census.
  Fact 1.0: The City of Yuma is a Home Rule Municipality.
  Fact 1.1: The City of Yuma is the most populous city in Yuma County, Colorado, United States.
  Fact 1.2: The population of the City of Yuma was 3,524 at the 2010 census.
Sentence 2: The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch Library in downtown Yuma.
  Fact 2.0: The Yuma County Library District serves the population of Yuma County, Arizona.
  Fact 2.1: The Yuma County Library District consists of the nearly 80,000 square foot Main Library located in Yuma.
  Fact 2.2: The Yuma County Library District has branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll.
  Fact 2.3: The first Yuma Library was a Carnegie library.
  Fact 2.4: The first Yuma Library opened February 24, 1921.
  Fact 2.5: The first Yuma Library opened with 1,053 volumes and seating for 20 persons.
  Fact 2.6: The Yuma Carnegie Library is located in Sunset Park.
  Fact 2.7: The Yuma Carnegie Library underwent several expansions and renovations over the years.
  Fact 2.8: The Yuma Carnegie Library underwent a $4.2 million renovation completed in 2009.
  Fact 2.9: The Yuma Carnegie Library still operates today as the Heritage Branch Library in downtown Yuma.
Sentence 3: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 3.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 3.1: The revived race was held on Saturday night under the lights.
  Fact 3.2: Phoenix is a long-considered popular Indy car track.
  Fact 3.3: Phoenix has a rich history of open wheel races.
  Fact 3.4: Phoenix had a spectacular crash involving Johnny Rutherford in 1980.
  Fact 3.5: Phoenix had the final career victory for Indy legend Mario Andretti in 1993.

Retrieved items:
<item 1>
Wheatland, California
Wheatland is the second-largest city by population in Yuba County, California, United States. The population was 3,456 at the 2010 census, up from 2,275 at the
2000 census. Wheatland is located southeast of Marysville.
</item 1>

<item 2>
Daytona International Speedway
On January 22, 2013, the track unveiled artist depictions of a renovated speedway. On July 5, 2013, ground was broken on the project that removed backstretch
seating and completely redevelop the frontstretch seating. The renovation to the speedway was constructed by Design - Builder Barton Malow Company in
partnership with Rossetti Architects. The project, named ``Daytona Rising '', was completed in January 2016, and cost US $400 million, placing emphasis on
improving fan experience with five expanded and redesigned fan entrances (called`` injectors''), as well as wider and more comfortable seating with more
restrooms and concession stands. After the renovations were completed, the track's grandstands include 101,000 permanent seats with the ability to increase
permanent seating to 125,000. The project was finished before the start of Speedweeks in 2016.
</item 2>

<item 3>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 3>

<item 4>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 4>

<item 5>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 5>

<item 6>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 6>

<item 7>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 7>

<item 8>
1967 Italian Grand Prix
This race is considered one of Jim Clark's greatest performances in Formula One. He led the race until lap 12 when he picked up a puncture and lost an entire
lap. He then spent the next 48 laps recovering through the field, taking the lead on lap 60, and pulled away. But on the final lap, a faulty fuel pump allowed
Jack Brabham and Surtees to pass the Scotsman and finish first and second, with Surtees ahead by less than a car length at the line. This was the second victory
for the Honda F1 team, and the last for the factory team until Jenson Button won the 2006 Hungarian Grand Prix. Some fans and journalists still consider this
race to be, in terms of race action and excitement, the greatest Grand Prix of all time.
</item 8>

<item 9>
1983 America's Cup
The 1983 America's Cup was the occasion of the first winning challenge to the New York Yacht Club, which had successfully defended the cup over a period of 132
years. An Australian syndicate representing the Royal Perth Yacht Club fielded the Australia II, skippered by John Bertrand, against defender Liberty, skippered
by Dennis Conner. Australia II won the match races to win the America's Cup, ending the longest winning streak in sporting history and ending U.S. domination of
the racing series.
</item 9>

<item 10>
Tucson, Arizona
Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held
in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole
city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same
year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
</item 10>

<item 11>
Wichita City Carnegie Library Building
The Wichita City Carnegie Library Building located at 220 S. Main Street in Wichita, Kansas, Sedgwick County, Kansas, United States, is a Carnegie library built
in 1915. It was listed on the National Register of Historic Places in 1987. The two-story, limestone Beaux Arts building stands in the southwestern part of
Wichita's central business district, directly south of the old City Hall. Its façade orientation is west. The building measures approximately one hundred and
twenty-eight feet from north to south and eighty-three feet from east to west. After the completion of Wichita's present library in 1966, the Wichita City
Carnegie Library Building served as city offices and the municipal court until the Wichita Omnisphere and Science Center established its tenancy in 1976,
followed by changing tenants.
</item 11>

<item 12>
Yuma County Library District
The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main
Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie
library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions
and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch
Library in downtown Yuma.
</item 12>

<item 13>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 13>

<item 14>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 14>

<item 15>
Yuma, Colorado
The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010
census.
</item 15>

<item 16>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 16>

<item 17>
Gadsden, Arizona
Gadsden is a census-designated place (CDP) in Yuma County, Arizona, United States. The population was 953 at the 2000 census. It is part of the Yuma
Metropolitan Statistical Area.
</item 17>

<item 18>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 18>

<item 19>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 19>

<item 20>
1963 Mexican Grand Prix
Jim Clark dominated the race from pole position, a time that was 1.7 seconds faster than anybody else. Mexico was considered one of his most successful venues.
His fastest lap of the race eclipsed his pole time by 0.7 seconds, and he lapped the entire field except for second and third behind him. He would eventually
score a total of five pole positions, four fastest laps and three victories at the venue in his Formula One career. This was also his sixth win, his sixth
fastest lap, and his sixth pole position of the nine races completed in 1963.
</item 20>
=== END ITEM id=ca671933083f1d2e ===

=== ITEM id=ed14e44ad7d8f017 ===
Gold sentences and facts:
Sentence 0: Hobcaw Barony is a tract on a peninsula called Waccamaw Neck between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina. Much of Hobcaw Barony is south of US Highway 17. The land was purchased by the investor, philanthropist, presidential advisor, and South Carolina native Bernard M. Baruch between 1905 and 1907 for a winter hunting retreat. Later, his eldest child, Belle W. Baruch, began purchasing the property from her father beginning in 1936. By 1956, Belle owned Hobcaw Barony entirely. Upon her death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research preserve. The property includes more than 37 historic buildings and structures representative of the eras of both 18th & 19th century rice cultivation and 20th century winter retreats. Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
  Fact 0.0: Hobcaw Barony is a tract on a peninsula called Waccamaw Neck.
  Fact 0.1: Hobcaw Barony lies between Winyah Bay and the Atlantic Ocean.
  Fact 0.2: Hobcaw Barony is in Georgetown County, South Carolina.
  Fact 0.3: Much of Hobcaw Barony is south of US Highway 17.
  Fact 0.4: Bernard M. Baruch, an investor, philanthropist, presidential advisor, and South Carolina native, purchased the land between 1905 and 1907 for a winter hunting retreat.
  Fact 0.5: Belle W. Baruch, the eldest child of Bernard M. Baruch, began purchasing the property from her father beginning in 1936.
  Fact 0.6: By 1956, Belle W. Baruch owned Hobcaw Barony entirely.
  Fact 0.7: Upon Belle W. Baruch's death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research preserve.
  Fact 0.8: Hobcaw Barony includes more than 37 historic buildings and structures.
  Fact 0.9: The historic buildings and structures represent the eras of 18th and 19th century rice cultivation and 20th century winter retreats.
  Fact 0.10: Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
Sentence 1: Winyah Bay is a coastal estuary that is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River in Georgetown County, in eastern South Carolina. Its name comes from the Winyaw, who used to inhabit the region during the eighteenth century. The historic port city of Georgetown is located on the bay, and the bay generally serves as the terminating point for the Grand Strand.
  Fact 1.0: Winyah Bay is a coastal estuary.
  Fact 1.1: Winyah Bay is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River.
  Fact 1.2: Winyah Bay is in Georgetown County, in eastern South Carolina.
  Fact 1.3: The name Winyah comes from the Winyaw, who used to inhabit the region during the eighteenth century.
  Fact 1.4: The historic port city of Georgetown is located on Winyah Bay.
  Fact 1.5: Winyah Bay generally serves as the terminating point for the Grand Strand.
Sentence 2: El Valle is a stratovolcano in central Panama and is the easternmost volcano along the Central American Volcanic Arc which has been formed by the subduction of the Nazca Plate below Central America. Some time prior to 200,000 years ago, the volcano underwent a huge eruption event that caused the top of the volcano to collapse into the empty magma chamber below forming a large caldera. Several lava domes have developed inside the caldera since the collapse—forming Cerro Pajita, Cerro Gaital and Cerro Caracoral peaks. Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama. But radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
  Fact 2.0: El Valle is a stratovolcano in central Panama.
  Fact 2.1: El Valle is the easternmost volcano along the Central American Volcanic Arc.
  Fact 2.2: The Central American Volcanic Arc has been formed by the subduction of the Nazca Plate below Central America.
  Fact 2.3: Some time prior to 200,000 years ago, El Valle underwent a huge eruption event.
  Fact 2.4: In that eruption, the top of El Valle collapsed into the empty magma chamber below, forming a large caldera.
  Fact 2.5: Several lava domes have developed inside the El Valle caldera since the collapse.
  Fact 2.6: The lava domes form Cerro Pajita, Cerro Gaital and Cerro Caracoral peaks.
  Fact 2.7: Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama.
  Fact 2.8: Radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
Sentence 3: By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest. Noted canal engineer Ferdinand de Lesseps led an initial attempt by France to build a sea - level canal. Beset by cost overruns due to the severe underestimation of the difficulties in excavating the rugged Panama land, heavy personnel losses in Panama due to tropical diseases, and political corruption in France surrounding the financing of the massive project, the project succeeded in only partially completing the canal.
  Fact 3.0: By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest.
  Fact 3.1: Noted canal engineer Ferdinand de Lesseps led an initial attempt by France to build a sea-level canal.
  Fact 3.2: The France-led canal project was beset by cost overruns.
  Fact 3.3: The cost overruns were due to the severe underestimation of the difficulties in excavating the rugged Panama land.
  Fact 3.4: The project suffered heavy personnel losses in Panama due to tropical diseases.
  Fact 3.5: The project suffered political corruption in France surrounding the financing of the massive project.
  Fact 3.6: The project succeeded in only partially completing the canal.

Retrieved items:
<item 1>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 1>

<item 2>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is long, and its largest tributary is the Snake River. Its drainage basin is roughly the size of France and extends
into seven US states and a Canadian province. The fourth-largest river in the United States by volume, the Columbia has the greatest flow of any North American
river entering the Pacific.
</item 2>

<item 3>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 3>

<item 4>
Francisco de Orellana
Francisco de Orellana (; 1511 – November 1546) was a Spanish explorer and conquistador. He completed the first known navigation of the entire length of the
Amazon River, which initially was named "Rio de Orellana." He also founded the city of Guayaquil in what is now Ecuador.
</item 4>

<item 5>
El Valle (volcano)
El Valle is a stratovolcano in central Panama and is the easternmost volcano along the Central American Volcanic Arc which has been formed by the subduction of
the Nazca Plate below Central America. Some time prior to 200,000 years ago, the volcano underwent a huge eruption event that caused the top of the volcano to
collapse into the empty magma chamber below forming a large caldera. Several lava domes have developed inside the caldera since the collapse—forming Cerro
Pajita, Cerro Gaital and Cerro Caracoral peaks. Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama. But
radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
</item 5>

<item 6>
Panama Canal Zone
Roosevelt was angered by the Colombians' actions, especially when the Colombian Senate made a counteroffer that was more financially advantageous to Colombia. A
Frenchman who had worked on his nation's canal efforts, Philippe Bunau - Varilla, represented Panamanian insurgents; he met with Roosevelt and with Secretary of
State John Hay, who saw to it that his principals received covert support. When the revolution came in November 1903, the United States intervened to protect
the rebels, who succeeded in taking over the province, declaring it independent as the Republic of Panama. Bunau - Varilla was initially the Panamanian
representative in the United States, though he was about to be displaced by actual Panamanians, and hastily negotiated a treaty, giving the United States a zone
20 miles (32 km) wide and full authority to pass laws to govern that zone. The Panama Canal Zone (Canal Zone, or Zone) excluded Panama City and Colón, but
included four offshore islands, and permitted the United States to add to the zone any additional lands needed to carry on canal operations.
</item 6>

<item 7>
Moche River
The Moche River is one of the rivers of the Pacific Ocean slope, located in the northern coast of Peru, in La Libertad Region. On both sides of this river is
the milenary Moche Valley. The Moche river goes through east to west the metropolitan area of Trujillo and its mouth is located in the Pacific Ocean in the
limits of Moche and Victor Larco both towns of Trujillo city.
</item 7>

<item 8>
Humaya River
The Humaya River is a river in the state of Sinaloa, Mexico, that connects to the Tamazula River in the city of Culiacán to form the Culiacán River. The source
of the river is the Sierra Madre Occidental mountains. The water flows from the north of the city. The water then flows to the Pacific Ocean.
</item 8>

<item 9>
Tijuana River
The Arroyo de las Palmas, the main tributary of the Tijuana River, flows out of the mountains to the east into the reservoir behind the Abelardo L. Rodríguez
Dam. Downstream from the Rodríguez Dam, water flows through Tijuana in a concrete channel to the international border; there it continues west through the
Tijuana River Valley for a distance of about nine miles to the estuary and then to the Pacific Ocean.
</item 9>

<item 10>
History of the Panama Canal
By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest. Noted canal engineer Ferdinand de
Lesseps led an initial attempt by France to build a sea - level canal. Beset by cost overruns due to the severe underestimation of the difficulties in
excavating the rugged Panama land, heavy personnel losses in Panama due to tropical diseases, and political corruption in France surrounding the financing of
the massive project, the project succeeded in only partially completing the canal.
</item 10>
=== END ITEM id=ed14e44ad7d8f017 ===

=== ITEM id=8a4edd3bc2aeb1b3 ===
Gold sentences and facts:
Sentence 0: Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe, specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
  Fact 0.0: Paul Bettany was born on 27 May 1971.
  Fact 0.1: Paul Bettany is an English actor.
  Fact 0.2: Paul Bettany is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe.
  Fact 0.3: Paul Bettany appeared in the Marvel Cinematic Universe films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil War (2016).
  Fact 0.4: Paul Bettany first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000).
  Fact 0.5: Paul Bettany appeared in director Brian Helgeland's film A Knight's Tale (2001).
  Fact 0.6: Paul Bettany has appeared in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and The Da Vinci Code (2006).
  Fact 0.7: The Da Vinci Code (2006) is an adaptation of the novel of the same name.
Sentence 1: A Beautiful Mind is the original soundtrack album, on the Decca Records label, of the 2001 film "A Beautiful Mind" starring Russell Crowe, Jennifer Connelly (who won the Academy Award for Best Supporting Actress for her role as "Alicia Nash"), Christopher Plummer and Paul Bettany. The original score and songs were composed and conducted by James Horner.
  Fact 1.0: A Beautiful Mind is the original soundtrack album, on the Decca Records label, of the 2001 film A Beautiful Mind.
  Fact 1.1: The film A Beautiful Mind stars Russell Crowe, Jennifer Connelly, Christopher Plummer and Paul Bettany.
  Fact 1.2: Jennifer Connelly won the Academy Award for Best Supporting Actress for her role as Alicia Nash in A Beautiful Mind.
  Fact 1.3: The original score and songs of A Beautiful Mind were composed and conducted by James Horner.

Retrieved items:
<item 1>
Iron Man (2008 film)
Iron Man is a 2008 American superhero film based on the Marvel Comics character of the same name, produced by Marvel Studios and distributed by Paramount
Pictures. It is the first film in the Marvel Cinematic Universe (MCU). The film was directed by Jon Favreau, with a screenplay by the writing teams of Mark
Fergus and Hawk Ostby and Art Marcum and Matt Holloway. It stars Robert Downey Jr. as Tony Stark / Iron Man, alongside Terrence Howard, Jeff Bridges, Shaun
Toub, and Gwyneth Paltrow. In Iron Man, Tony Stark, an industrialist and master engineer, builds a powered exoskeleton and becomes the technologically advanced
superhero Iron Man.
</item 1>

<item 2>
Black Widow (Natasha Romanova)
Feige indicated interest in doing a solo Black Widow film in September 2010 and in February 2014, development work had begun on it, with Jac Schaeffer hired in
January 2018 to write the script. That July, Cate Shortland was hired to direct. Previously, director Neil Marshall had expressed interest in directing the
film. Black Widow appears in the 2013 direct - to - video anime film Iron Man: Rise of Technovore, voiced by Clare Grant. Black Widow teams up with The Punisher
in the anime film Avengers Confidential: Black Widow & Punisher, voiced by Jennifer Carpenter.
</item 2>

<item 3>
Black Widow (Natasha Romanova)
Scarlett Johansson portrayed the character in the films Iron Man 2 (2010), The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of
Ultron (2015), Captain America: Civil War (2016), Avengers: Infinity War (2018) and the Untitled Avengers film (2019) as a part of the Marvel Cinematic Universe
franchise.
</item 3>

<item 4>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 4>

<item 5>
Ant-Man (film)
Additionally, John Slattery and Hayley Atwell reprise their roles as Howard Stark and Peggy Carter, respectively, from previous MCU media. Slattery stated that
his involvement in Ant - Man was ``not that much more ''than his participation in Iron Man 2, while Atwell described her appearance as being`` more of a
cameo''. Abby Ryder Fortson portrays Cassie, the daughter of Lang and Maggie; Gregg Turkington appears as Dale, the manager of a Baskin - Robbins store; and
Martin Donovan plays Mitchell Carson, a former member of S.H.I.E.L.D. who works for Hydra and looks to purchase the Yellowjacket technology. YouTuber Anna Akana
portrays a writer in Luis' story at the end of the film. Garrett Morris, who portrayed Ant - Man in a Saturday Night Live sketch, appears as a taxi driver. Ant
- Man co-creator Stan Lee makes a cameo appearance in the film as a bartender. Chris Evans and Sebastian Stan make uncredited appearances during the
post-credits scene as Steve Rogers / Captain America and Bucky Barnes / Winter Soldier, respectively.
</item 5>

<item 6>
Samuel L. Jackson
With Jackson's permission, his likeness was used for the Ultimate version of the Marvel Comics character Nick Fury. He has also played Fury in the Marvel
Cinematic Universe (MCU) films Iron Man (2008), Iron Man 2 (2010), Thor (2011), Captain America: The First Avenger (2011), The Avengers (2012), Captain America:
The Winter Soldier (2014), and Avengers: Age of Ultron (2015) as well as the TV show Marvel's Agents of S.H.I.E.L.D..
</item 6>

<item 7>
Black Widow (Natasha Romanova)
Scarlett Johansson portrayed the character in the films Iron Man 2 (2010), The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of
Ultron (2015) and Captain America: Civil War (2016) as a part of the Marvel Cinematic Universe franchise.
</item 7>

<item 8>
Iron Man 3
Iron Man 3 (stylized onscreen as Iron Man Three) is a 2013 American superhero film based on the Marvel Comics character Iron Man, produced by Marvel Studios and
distributed by Walt Disney Studios Motion Pictures. It is the sequel to 2008's Iron Man and 2010's Iron Man 2, and the seventh film in the Marvel Cinematic
Universe (MCU). The film was directed by Shane Black from a screenplay he co-wrote with Drew Pearce, and stars Robert Downey Jr. as Tony Stark / Iron Man,
alongside Gwyneth Paltrow, Don Cheadle, Guy Pearce, Rebecca Hall, Stephanie Szostak, James Badge Dale, Jon Favreau, and Ben Kingsley. In Iron Man 3, Tony Stark
deals with posttraumatic stress disorder caused by the events of The Avengers, while investigating a string of terrorist attacks led by the mysterious Mandarin,
and comes into a conflict with an old enemy: Aldrich Killian.
</item 8>

<item 9>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 9>

<item 10>
Black Widow (Natasha Romanova)
In 2004, Lionsgate Entertainment announced that a Black Widow motion picture, featuring the Natasha Romanova version, was in the script stage by screenwriter -
director David Hayter. Lionsgate subsequently dropped the project. The Ultimate version of Black Widow appears in the Ultimate Avengers animated direct - to -
video movie and its sequel, Ultimate Avengers 2, voiced by Olivia d'Abo. Scarlett Johansson portrays Natasha Romanoff / Black Widow in the Marvel Cinematic
Universe, beginning in 2010. Johansson made her debut appearance in Iron Man 2. She was cast after a scheduling conflict forced Emily Blunt to drop out of the
part. Johansson reprised the role in The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of Ultron (2015), Captain America: Civil War
(2016), Avengers: Infinity War (2018) and will do so again for Infinity War's untitled 2019 sequel.
</item 10>
=== END ITEM id=8a4edd3bc2aeb1b3 ===
