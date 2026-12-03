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

=== ITEM id=6d21986594652cf0 ===
Gold sentences and facts:
Sentence 0: Kimbrough Memorial Stadium is a stadium in Canyon, Texas. It is owned by Canyon Independent School District, and is primarily primarily used for American football. It is the home stadium for Canyon High School and Randall High School of Canyon Independent School District, and is the former home of West Texas A&M University. The stadium holds 20,000 people and was built in 1959. It was originally called Buffalo Bowl on Canyon Hill but was renamed Kimbrough Memorial Stadium in 1971 in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
  Fact 0.0: Kimbrough Memorial Stadium is a stadium in Canyon, Texas.
  Fact 0.1: Kimbrough Memorial Stadium is owned by Canyon Independent School District.
  Fact 0.2: Kimbrough Memorial Stadium is primarily used for American football.
  Fact 0.3: Kimbrough Memorial Stadium is the home stadium for Canyon High School.
  Fact 0.4: Kimbrough Memorial Stadium is the home stadium for Randall High School of Canyon Independent School District.
  Fact 0.5: Kimbrough Memorial Stadium is the former home of West Texas A&M University.
  Fact 0.6: Kimbrough Memorial Stadium holds 20,000 people.
  Fact 0.7: Kimbrough Memorial Stadium was built in 1959.
  Fact 0.8: Kimbrough Memorial Stadium was originally called Buffalo Bowl on Canyon Hill.
  Fact 0.9: Kimbrough Memorial Stadium was renamed in 1971.
  Fact 0.10: Kimbrough Memorial Stadium was renamed in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
Sentence 1: Canyon is a city in, and the county seat of, Randall County, Texas, United States. The population was 13,303 at the 2010 census. It is part of the Amarillo, Texas, metropolitan statistical area. Canyon is the home of West Texas A&M University and Panhandle–Plains Historical Museum, and the world-famous outdoor musical drama "Texas".
  Fact 1.0: Canyon is a city in Randall County, Texas, United States.
  Fact 1.1: Canyon is the county seat of Randall County, Texas.
  Fact 1.2: The population of Canyon was 13,303 at the 2010 census.
  Fact 1.3: Canyon is part of the Amarillo, Texas, metropolitan statistical area.
  Fact 1.4: Canyon is the home of West Texas A&M University.
  Fact 1.5: Canyon is the home of the Panhandle-Plains Historical Museum.
  Fact 1.6: Canyon is the home of the world-famous outdoor musical drama 'Texas'.

Retrieved items:
<item 1>
Ted Wright Stadium
Ted Wright Stadium is a 13,500-seat multi-purpose stadium in Savannah, Georgia. The facility is located on the campus of Savannah State University and is named
in honor of Theodore Wright who served as the Tiger's head football coach from 1947-1949.
</item 1>

<item 2>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 2>

<item 3>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 3>

<item 4>
Broken Bow Memorial Stadium
Historic Broken Bow Memorial Stadium has served as the home of the Broken Bow Savages, since it was constructed in 1936 by the National Youth Administration, a
part of the Works Progress Administration.
</item 4>

<item 5>
Pohang Baseball Stadium
Pohang Baseball Stadium is a baseball stadium in Pohang, South Korea. The stadium is currently being used as a second home of the KBO League team Samsung Lions.
</item 5>

<item 6>
Trammels, Missouri City, Texas
Trammels was an unincorporated area near State Highway 6 in eastern Fort Bend County. The one-time community was annexed by the municipality of Missouri City, a
Houston suburb. Trammels was located fourteen miles northeast of Richmond at the junction of a graded and drained road and Texas State Highway 6.
</item 6>

<item 7>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 7>

<item 8>
Borough House Plantation
Borough House Plantation, also known as Borough House, Hillcrest Plantation and Anderson Place, is an historic plantation on South Carolina Highway 261, north
of its intersection with U.S. Route 76/US Route 378 in Stateburg, in the High Hills of Santee near Sumter, South Carolina. A National Historic Landmark, the
plantation is noted as the largest assemblage of high-style pisé (rammed earth) structures in the United States. The main house and six buildings on the
plantation were built using this technique, beginning in 1821. The plantation is also notable as the home of Confederate Army General Richard H. Anderson.
</item 8>

<item 9>
Broward Correctional Institution
The Broward Correctional Institution (BCI) was a correctional facility located in the former Country Estates CDP and in Southwest Ranches, Florida, operated by
the Florida Department of Corrections. The Region IV Correctional Facility Office is located on the grounds of Broward Correctional Institution in the former
Country Estates CDP. The prison was in proximity to Pembroke Pines. It was located along Sheridan Street, near U.S. Route 27.
</item 9>

<item 10>
Daejeon Hanbat Baseball Stadium
The Daejeon Hanbat Baseball Stadium, also known as the Hanwha Life Insurance Eagles Park due to sponsorship reasons, is a baseball park in Daejeon, South Korea.
The stadium is located in southern skirt of Daejeon, vicinity of Daejeon Station. Located in Daejeon Hanbat Sports Complex with other main sports facilities in
Daejeon, it is currently used as home of Hanwha Eagles of Korea Professional Baseball League.
</item 10>

<item 11>
Durham Bulls
The Durham Bulls are a professional minor league baseball team that currently plays in the International League. The Bulls play their home games at Durham Bulls
Athletic Park in the downtown area of Durham, North Carolina. Durham Bulls Athletic Park is often called the "DBAP" or "D-Bap". The Bulls are the Triple-A
affiliate of the Tampa Bay Rays. Established in 1902 as the Durham Tobacconists and disbanded many times over the years, the Bulls became internationally famous
following the release of the 1988 movie "Bull Durham" starring Kevin Costner, Tim Robbins, and Susan Sarandon.
</item 11>

<item 12>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team, and as the temporary home of the Los Angeles Rams of the
National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim, California, and is serving
as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood, California. The facility has a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL.
</item 12>

<item 13>
Kimbrough Memorial Stadium
Kimbrough Memorial Stadium is a stadium in Canyon, Texas. It is owned by Canyon Independent School District, and is primarily primarily used for American
football. It is the home stadium for Canyon High School and Randall High School of Canyon Independent School District, and is the former home of West Texas A&M
University. The stadium holds 20,000 people and was built in 1959. It was originally called Buffalo Bowl on Canyon Hill but was renamed Kimbrough Memorial
Stadium in 1971 in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
</item 13>

<item 14>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 14>

<item 15>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 15>

<item 16>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team of the Pac - 12 Conference. It is also the temporary home of
the Los Angeles Rams of the National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim,
and is serving as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood. The facility had a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL. USC, which operates and
manages the Coliseum, began a major renovation of the stadium in early 2018. During the renovation project the seating capacity will be 78,467. Once USC
completes the renovation in 2019, the seating capacity will be 77,500.
</item 16>

<item 17>
Bowling Green Ballpark
Bowling Green Ballpark was designed by architectural firm DLR Group. The outfield wall in Bowling Green Ballpark is unique in that it is concave in right-center
because of the shape of a pre-existing road behind the field. The large video board in right-center includes a 16-foot by 32-foot video screen. Embedded in the
left field wall is a 6-foot by 68-foot LED display board, behind which is a picnic area. There are two grass lawn seating areas- one in left-center and one at
the right field line. The kids play area boasts an inflatable customized with the Hot Rods' logo, a carousel, and a playground. The Reinhart Club is a bar
located on suite level directly behind home plate. Also on the suite level are 10 suites, the Hall of Fame suite, and a party deck, The Coca-Cola Deck.
</item 17>

<item 18>
Khimki Basketball Center
Khimki Basketball Center, or Khimki Basketball Center of Moscow Region, is an indoor sporting arena that is located in Khimki, Moscow Region, Russia. The total
seating capacity of the arena for basketball games is 5,025, which includes the arena's lounge areas. The arena's regular fan seating capacity is 4,000. It is
the home arena of the VTB United League professional basketball club Khimki Moscow Region. The arena can also be used to host concerts.
</item 18>

<item 19>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 19>

<item 20>
Clay Center Township, Clay County, Kansas
Clay Center Township is a township in Clay County, Kansas, USA. As of the 2000 census, its population was 368.
</item 20>
=== END ITEM id=6d21986594652cf0 ===

=== ITEM id=fb5b4b9cf56cdd89 ===
Gold sentences and facts:
Sentence 0: Ward Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 1,109 and it contained 495 housing units.
  Fact 0.0: Ward Township is one of eleven townships in Randolph County, Indiana.
  Fact 0.1: As of the 2010 census, Ward Township's population was 1,109.
  Fact 0.2: As of the 2010 census, Ward Township contained 495 housing units.
Sentence 1: Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's first capital.
  Fact 1.0: The county's motto is "Where Illinois Began."
  Fact 1.1: The county's motto is owing to its role in the state's history.
  Fact 1.2: The county contains the historically important village of Kaskaskia.
  Fact 1.3: Kaskaskia is Illinois's first capital.
Sentence 2: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 2.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 2.1: The land Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 2.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 2.3: The first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 2.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 2.5: Settlers from Kentucky, Virginia, and as far as North Carolina came to the city.
  Fact 2.6: By 1832, Senator Calhoun had fallen out of favor with the public.
  Fact 2.7: By 1832, the town renamed itself Springfield after Springfield, Massachusetts.
  Fact 2.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley, known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 2.9: Springfield, Massachusetts had built itself up from frontier outpost to national power through ingenuity, an example that the newly named Springfield, Illinois sought to emulate.
  Fact 2.10: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 2.11: Kaskaskia continued as the capital through statehood in 1818 and through the first year as a state in 1819.
  Fact 2.12: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 2.13: Springfield became the third and current capital of Illinois in 1839.
  Fact 2.14: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 2.15: Abraham Lincoln and his associates were nicknamed the "Long Nine" for their combined height of 54 feet (16 m).
Sentence 3: WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
  Fact 3.0: WIZE (1340 AM), branded WIZE AM 1340, is a commercial radio station in Springfield, Ohio.
  Fact 3.1: WIZE is owned by iHeartMedia, Inc. as part of their Dayton cluster.
  Fact 3.2: WIZE's main format is classic country, targeted towards Springfield.
  Fact 3.3: WIZE's transmitter is located in Springfield.
  Fact 3.4: WIZE's former studios are located in Springfield.

Retrieved items:
<item 1>
Winter Saloon
The Winter Saloon, also known as Harm's Bar, is a historic structure in Norwood Young America, Minnesota, United States. The building was placed on the National
Register of Historic Places (NRHP) on January 4, 1980.
</item 1>

<item 2>
Southeast Library
Southeast Library's building was designed by master architect Ralph Rapson and originally functioned as a credit union for university and state employees. It
opened as a library in 1967. The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December
29, 1966. It opened as the new Southeast Library on December 26, 1967.
</item 2>

<item 3>
Patch Grove, Wisconsin
Patch Grove is a village in Grant County, Wisconsin, United States. The population was 198 at the 2010 census. The village is located within the Town of Patch
Grove.
</item 3>

<item 4>
Dow City, Iowa
Dow City is a city in Crawford County, Iowa, United States, along the Boyer River. The population was 510 at the 2010 census.
</item 4>

<item 5>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 5>

<item 6>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 6>

<item 7>
Bridge in Clinton Township
Bridge in Clinton Township is a historic Pratt through truss bridge located in Clinton Township, Venango County, Pennsylvania. It was built by the Smith Bridge
Company of Toledo, Ohio in 1887. It measures and crosses the Scrubgrass Creek.
</item 7>

<item 8>
Hill, Wisconsin
Hill is a town in Price County, Wisconsin, United States. The population was 364 at the 2000 census. Timms Hill, the highest point in Wisconsin, is located in
the town of Hill.
</item 8>

<item 9>
WIKK
WIKK (103.5 FM, "The Eagle") is a radio station broadcasting a classic rock format and licensed to serve the community of Newton, Illinois, United States. The
station is currently owned by Forcht Broadcasting and features programming from Westwood One.
</item 9>

<item 10>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 10>

<item 11>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 11>

<item 12>
Coles Bashford
Coles Bashford (January 24, 1816 – April 25, 1878) was an American lawyer and politician who became the fifth Governor of Wisconsin, and one of the founders of
the U.S. Republican Party. His one term as governor ended in a bribery scandal that ended in him fleeing Wisconsin, but he was later instrumental in the
government of the newly formed Arizona Territory.
</item 12>

<item 13>
Tucson, Arizona
Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held
in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole
city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same
year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
</item 13>

<item 14>
Winyah Bay
Winyah Bay is a coastal estuary that is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River in Georgetown County, in
eastern South Carolina. Its name comes from the Winyaw, who used to inhabit the region during the eighteenth century. The historic port city of Georgetown is
located on the bay, and the bay generally serves as the terminating point for the Grand Strand.
</item 14>

<item 15>
Waubonsie State Park
Waubonsie State Park is a state park of Iowa, US, located in the Loess Hills region. It is named for Chief Wabaunsee of Potawatomi tribe.
</item 15>

<item 16>
Vevay, Indiana
Vevay ( ) is a town located in Jefferson Township, Switzerland County, Indiana, United States, along the Ohio River. It is the county seat of Switzerland
County. The population was 1,683 at the 2010 census.
</item 16>

<item 17>
Dan Reitz
Dan Reitz (born 1954) is a former Democratic member of the Illinois House of Representatives, representing the 116th District from his July 23, 1997 appointment
until he stepped down in May 2011. Jerry Costello II was appointed to serve the remainder of Reitz's term.
</item 17>

<item 18>
Wewela, South Dakota
Wewela (Lakota: "wiwíla"; "A spring") is an unincorporated community in Tripp County, South Dakota, United States. Wewela is located on U.S. Route 183 near the
Nebraska border south of Colome.
</item 18>

<item 19>
Ward Township, Randolph County, Indiana
Ward Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 1,109 and it contained 495 housing units.
</item 19>

<item 20>
Candlewick Lake, Illinois
Candlewick Lake is an unincorporated, gated community in Boone County, Illinois, United States. Candlewick Lake is located between Poplar Grove and Timberlane;
the community includes a lake with the same name. It is part of the Rockford, Illinois Metropolitan Statistical Area.
</item 20>

<item 21>
Bartow, West Virginia
Bartow is a census-designated place (CDP) in Pocahontas County, West Virginia, USA. As of the 2010 census, its population was 111.
</item 21>

<item 22>
Menomonie (town), Wisconsin
Menomonie is a town in Dunn County, Wisconsin, United States. The population was 3,174 at the 2000 census. The unincorporated communities of Cedar Falls and
Irvington lie within the town, as does most of the City of Menomonie.
</item 22>

<item 23>
Glasgow, Delaware
Glasgow is a census-designated place (CDP) in New Castle County, Delaware, United States. The population was 14,303 at the 2010 census.
</item 23>

<item 24>
Oklahoma City
Oklahoma City was settled on April 22, 1889, when the area known as the "Unassigned Lands" was opened for settlement in an event known as "The Land Run". Some
10,000 homesteaders settled the area that would become the capital of Oklahoma. The town grew quickly; the population doubled between 1890 and 1900. Early
leaders of the development of the city included Anton Classen, John Shartel, Henry Overholser and James W. Maney.
</item 24>

<item 25>
WAJI
WAJI (95.1 FM) is a radio station broadcasting an adult contemporary format. Licensed to Fort Wayne, Indiana, United States, the station is currently owned by
Sarkes Tarzian, Inc.
</item 25>

<item 26>
Aurora, Waushara County, Wisconsin
Aurora is a town in Waushara County, Wisconsin, United States. The population was 971 at the 2000 census. The unincorporated community of Auroraville is located
in the town, and the city of Berlin is adjacent to the town.
</item 26>

<item 27>
Nassau Valley Vineyards
Nassau Valley Vineyards was the first winery in the state of Delaware in the United States, and is currently the largest in the state. When jazz singer Peggy
Raley decided to open a winery in Delaware, she first had to get the local state legislature to pass a law allowing wineries in the state. By 1991 she drafted
the necessary legislation, and she obtained a license and opened the vineyard in 1993. Until October 2007, when Pizzadili Winery opened, it was the first and
only winery in the state. There are eight acres of property at the site, and it caters to the beach-bound tourist traffic in the area.
</item 27>

<item 28>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 28>

<item 29>
Jackson Township, Randolph County, Indiana
Jackson Township is one of eleven townships in Randolph County, Indiana, United States. As of the 2010 census, its population was 619 and it contained 250
housing units.
</item 29>

<item 30>
Nepeuskun, Wisconsin
Nepeuskun, sometimes called Nepeuskin is a town in Winnebago County, Wisconsin, United States. The population was 710 at the 2010 census. The unincorporated
communities of Koro and Rush Lake are located in the town.
</item 30>

<item 31>
Warsaw
After World War II, under a Communist regime set up by the conquering Soviets, the "Bricks for Warsaw" campaign was initiated, and large prefabricated housing
projects were erected in Warsaw to address the housing shortage, along with other typical buildings of an Eastern Bloc city, such as the Palace of Culture and
Science, a gift from the Soviet Union. The city resumed its role as the capital of Poland and the country's centre of political and economic life. Many of the
historic streets, buildings, and churches were restored to their original form. In 1980, Warsaw's historic Old Town was inscribed onto UNESCO's World Heritage
list.
</item 31>

<item 32>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 32>

<item 33>
Jerome Quinn
Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board
of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
</item 33>

<item 34>
William B. Broydrick
William B. Broydrick (born October 30, 1948 in Boston, Massachusetts), was a member of the Wisconsin State Assembly, serving in the 16th Assembly District. He
graduated from Cornell University with a B.A. in Government in 1970 and attended Johns Hopkins University 1970-1971. Broydrick is married with one child.
</item 34>

<item 35>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 35>

<item 36>
WCCO-TV
WCCO-TV, virtual channel 4 (UHF digital channel 32), is a CBS owned-and-operated television station, licensed to Minneapolis, Minnesota, United States and
serving the Twin Cities television market. The station is owned by the CBS Television Stations subsidiary of CBS Corporation. WCCO-TV's studios are located on
South 11th Street along Nicollet Mall in downtown Minneapolis, and its transmitter is located at the Telefarm complex in Shoreview, Minnesota.
</item 36>

<item 37>
WNAM
WNAM (1280 AM) is an adult standards formatted radio station licensed to Neenah-Menasha, Wisconsin, that serves the Appleton-Oshkosh area. The station is owned
by Cumulus Media. It uses the "America's Best Music" format supplied by co-owned Westwood One, that combines soft oldies and soft adult contemporary music with
a few standards songs each hour.
</item 37>

<item 38>
Świecie County
Świecie County () is a unit of territorial administration and local government (powiat) in Kuyavian-Pomeranian Voivodeship, north-central Poland. It came into
being on January 1, 1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Świecie, which lies
north of Toruń and north-east of Bydgoszcz. The only other town in the county is Nowe, lying north-east of Świecie.
</item 38>

<item 39>
Minnesota State Capitol
The Minnesota State Capitol is the seat of government for the U.S. state of Minnesota, in its capital city of Saint Paul. It houses the Minnesota Senate,
Minnesota House of Representatives, the office of the Attorney General and the office of the Governor. The building also includes a chamber for the Minnesota
Supreme Court, although court activities usually take place in the neighboring Minnesota Judicial Center.
</item 39>

<item 40>
Hubbard, Ohio
Hubbard is a city in Trumbull County, Ohio, United States. It is formed from part of Hubbard Township, which was formed from the Connecticut Western Reserve.
The population was 7,874 at the 2010 census. It is part of the Youngstown-Warren-Boardman, OH-PA Metropolitan Statistical Area.
</item 40>

<item 41>
Wausaukee (town), Wisconsin
Wausaukee is a town in Marinette County, Wisconsin, United States. The estimated population was 573 in 2011. The Village of Wausaukee is located within the
town. The unincorporated community of Cedarville is located partially in the town.
</item 41>

<item 42>
Winding Gulf, West Virginia
Winding Gulf is an unincorporated community in Raleigh County, West Virginia, United States. Winding Gulf is located on Winding Gulf south of Sophia.
</item 42>

<item 43>
Calgary-West
Calgary-West (formerly styled Calgary West from 1957 to 1971) is a provincial electoral district for the Legislative Assembly of Alberta, Canada.
</item 43>

<item 44>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 44>

<item 45>
Area codes 715 and 534
North American telephone area codes 715 and 534 are state of Wisconsin area codes covering most of the northern part of the state.
</item 45>

<item 46>
Weber City, Virginia
Weber City is an incorporated town in Scott County, Virginia, United States. The population was 1,327 at the 2010 census. It is part of the Kingsport–Bristol
(TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as
the "Tri-Cities" region.
</item 46>

<item 47>
Green Township, Randolph County, Indiana
Green Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 957 and it contained 404 housing units.
</item 47>

<item 48>
WNWZ
WNWZ (1410 AM, "Magic 104.9") is a radio station broadcasting an urban adult contemporary format, licensed to Grand Rapids, Michigan.
</item 48>

<item 49>
Carlinville Chapter House
The Carlinville Chapter House is a historic building located at 111 S. Charles St. in Carlinville, Illinois. The building was constructed between 1909 and 1910
as a meetinghouse for Carlinville's chapter of the American Woman's League. The American Woman's League was a political and social organization founded by
magazine publisher Edward Gardner Lewis in 1908. The organization was created to promote feminist causes, particularly the women's suffrage movement; Lewis also
intended for the organization to promote and sell his women's magazines. Lewis commissioned the St. Louis architectural firm of Helfensteller, Hirsch & Watson
to design five classes of buildings which the League would use as meetinghouses. The Carlinville Chapter House is an example of a Class I building, which was
designed for clubs with 30 to 60 members. The building was designed in the Prairie School style and cost $1,200. After the club disbanded, the building was
converted to a private home.
</item 49>

<item 50>
Warsaw
Warsaw remained the capital of the Polish–Lithuanian Commonwealth until 1796, when it was annexed by the Kingdom of Prussia to become the capital of the
province of South Prussia. Liberated by Napoleon's army in 1806, Warsaw was made the capital of the newly created Duchy of Warsaw. Following the Congress of
Vienna of 1815, Warsaw became the centre of the Congress Poland, a constitutional monarchy under a personal union with Imperial Russia. The Royal University of
Warsaw was established in 1816.
</item 50>

<item 51>
Justice, West Virginia
Justice is a census-designated place in Mingo County, West Virginia, United States. Justice is located on U.S. Route 52 southeast of Gilbert. Justice has a post
office with ZIP code 24851. As of the 2010 census, its population was 412.
</item 51>

<item 52>
Wayne Waddell
Leo Wayne Waddell (born October 14, 1948) is a Shreveport businessman and a Republican former member of the Louisiana House of Representatives from District 5
in Caddo Parish. He ran unopposed in the 2007 nonpartisan blanket primary but resigned before he completed his third term in the body.
</item 52>

<item 53>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 53>

<item 54>
York, Upper Canada
The Town of York was the second capital of the district of Upper Canada and the predecessor to Toronto (1834). It was established in 1793 by Lieutenant -
Governor John Graves Simcoe as a ``temporary ''location for the capital of Upper Canada, while he made plans to build a capital near today's London, Ontario.
Simcoe renamed the location York after Prince Frederick, Duke of York and Albany, George III's second son. Simcoe gave up his plan to build a capital at London,
and York became the permanent capital of Upper Canada on February 1, 1796. That year Simcoe returned to Britain and was temporarily replaced by Peter Russell.
</item 54>

<item 55>
WFMK
WFMK (99.1 FM) is an adult contemporary radio station licensed to East Lansing, Michigan and serving the Lansing radio market. The station is owned by
Townsquare Media and broadcasts in HD radio.
</item 55>

<item 56>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 56>

<item 57>
Wedington Woods, Arkansas
Wedington Woods is an unincorporated community in Litteral Township, Washington County, Arkansas, United States. It is located west of Fayetteville, north of
Wedington Drive. A small grass airport exists named Wedington Woods Airport.
</item 57>

<item 58>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 58>

<item 59>
WHRZ-LP
WHRZ-LP (104.1 FM) also known as The Z, is a non-commercial low-power FM radio station located in Spartanburg, South Carolina. The station is licensed by the
FCC to broadcast with an ERP of 47 watts (.047 kW).
</item 59>

<item 60>
Central Wisconsin Airport
Central Wisconsin Airport , referred to as "C-Way", is a public airport located southeast of the central business district of Mosinee, in Marathon County,
Wisconsin, United States. It is owned by Marathon County and Portage County. It is included in the Federal Aviation Administration (FAA) National Plan of
Integrated Airport Systems for 2019–2023, in which it is categorized as a non-hub primary commercial service facility. It is the fifth busiest of eight
commercial airports in Wisconsin in terms of passengers served.
</item 60>

<item 61>
Hobcaw Barony
Hobcaw Barony is a tract on a peninsula called Waccamaw Neck between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina. Much of Hobcaw
Barony is south of US Highway 17. The land was purchased by the investor, philanthropist, presidential advisor, and South Carolina native Bernard M. Baruch
between 1905 and 1907 for a winter hunting retreat. Later, his eldest child, Belle W. Baruch, began purchasing the property from her father beginning in 1936.
By 1956, Belle owned Hobcaw Barony entirely. Upon her death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research
preserve. The property includes more than 37 historic buildings and structures representative of the eras of both 18th & 19th century rice cultivation and 20th
century winter retreats. Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
</item 61>

<item 62>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 62>

<item 63>
Wipac
Wipac is a British automotive engineering company based in Buckingham. The company resulted from a merger in 1941 of the British subsidiary of the American
Witherbee Igniter Company (Wico) and British spark plug manufacturer Pacy to become the Wico-Pacy in Bletchley before eventually becoming the Wipac brand which
became well known in the UK for car and motorbike accessories including driving lamps and windscreen wiper blades. Wipac moved to Buckingham in 1959 with 500
employees.
</item 63>

<item 64>
Washington (state)
Washington (/ ˈwɒʃɪŋtən / (listen)) is a state in the Pacific Northwest region of the United States. Named after George Washington, the first President of the
United States, the state was made out of the western part of the Washington Territory, which had been ceded by Britain in 1846 in accordance with the Oregon
Treaty in the settlement of the Oregon boundary dispute. It was admitted to the Union as the 42nd state in 1889. Olympia is the state capital. Washington is
sometimes referred to as Washington State or the State of Washington to distinguish it from Washington, D.C., the capital of the U.S., which is often shortened
to Washington.
</item 64>

<item 65>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 65>

<item 66>
New Albin, Iowa
New Albin is a city in Iowa Township, Allamakee County, Iowa, United States. It is the farthest northeast town in Iowa, located on the Mississippi River and the
Minnesota border. The population was 522 at the 2010 census.
</item 66>

<item 67>
Gilbert House (Worthington, Ohio)
The Gilbert House is a small historic residence in the city of Worthington, Ohio, United States. Constructed in the 1820s and later moved to the present
location, it has been named a historic site.
</item 67>

<item 68>
Leroy M. Zimmerman
Leroy M. Zimmerman (December 27, 1932 – December 6, 2002), was a Republican member of the Pennsylvania House of Representatives.
</item 68>

<item 69>
Anita, Iowa
Anita is a city in Cass County, Iowa, United States, platted in 1869 and incorporated in 1875. The population was 972 at the 2010 census. Lake Anita State Park
is located just outside the town.
</item 69>

<item 70>
2018 Wisconsin gubernatorial election
The 2018 Wisconsin gubernatorial election will take place on November 6, 2018, to determine the governor and lieutenant governor of the U.S. state of Wisconsin.
It will occur concurrently with the election of Wisconsin's Class I U.S. Senate seat, as well as other elections to the United States Senate in other states and
elections to the United States House of Representatives and various state and local elections.
</item 70>

<item 71>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 71>

<item 72>
WADK
WADK (1540 AM) is a radio station licensed to serve Newport, Rhode Island. The station is owned by 3G Broadcasting, Inc. It airs a News/Talk format, with Jazz
airing each weekend and local high school football and Salve Regina University college football home games during the autumn.
</item 72>

<item 73>
Jamie Ward
Jamie John Ward (born 12 May 1986) is an English-born Northern Irish professional footballer who plays as a striker or a winger. Born in Birmingham he began his
career with his home-town club Aston Villa but failed to break into the first team and following a spell on loan at Stockport County he joined Torquay United.
From there Ward had signed first for Chesterfield and then Sheffield United before joining Derby County in 2011 and later Nottingham Forest in 2015. Qualifying
through his grandfather, he plays for the Northern Ireland national team.
</item 73>

<item 74>
Hazelton, Idaho
Hazelton is a city in Jerome County, Idaho, United States. The population was 753 at the 2010 census. It is part of the Twin Falls, Idaho Micropolitan
Statistical Area.
</item 74>

<item 75>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 75>

<item 76>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 76>

<item 77>
States of Nigeria
The Federal Capital Territory was established in 1991. In 1987 two new states were established, followed by another nine in 1991, bringing the total to 30. The
latest change, in 1996, resulted in the present number of 36 states.
</item 77>

<item 78>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 78>

<item 79>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 79>

<item 80>
Weldon, California
Weldon is a census-designated place (CDP) in Kern County, California, United States. It sits at the southeast tip of Lake Isabella. Weldon is located
east-southeast of Wofford Heights, at an elevation of . The population was 2,642 at the 2010 census, up from 2,387 at the 2000 census.
</item 80>

<item 81>
WRMN
WRMN (1410 AM) is an American radio station licensed to serve the community of Elgin, Illinois. The station's broadcast license is held by Elgin Community
Broadcasting LLC.
</item 81>

<item 82>
Waukee High School
Waukee High School (also known as Waukee Senior High School) is a three-year public high school in Waukee, Iowa, United States. The school hosts grades 10-12.
It is run by the Waukee Community School District. Freshmen attend one of two separate 8/9 schools, Prairieview or Timberline.
</item 82>

<item 83>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 83>

<item 84>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 84>

<item 85>
Great Wolf Resorts
Black Wolf Lodge was founded in 1997 by brothers Jack and Andrew ``Turk ''Waterman, the original owners of Noah's Ark water park in Wisconsin Dells, Wisconsin.
Black Wolf Lodge was purchased by The Great Lakes Company in 1999. Later that year, founders Marc Vaccaro and Bruce Neviaser changed the name to Great Wolf
Lodge and the company headquarters were established in Madison, Wisconsin. In 2001, the company built a second location in Sandusky, Ohio, and named it Great
Bear Lodge. When a third location opened in 2003, the decision was made to place all future parks under the Great Wolf Lodge banner. The name of the Ohio
location was changed to Great Wolf Lodge in 2004. The chain has since added twelve additional locations and has one in development.
</item 85>

<item 86>
List of capitals in the United States
Washington, D.C. is the current federal capital city of the United States, as it has been since 1800. Each U.S. state has its own capital city, as do many of
its Insular areas. Historically, most states have not changed their capital city since becoming a state, but the capital cities of their respective preceding
colonies, territories, kingdoms, and republics typically changed multiple times. There have also been other governments within the current borders of the United
States with their own capitals, such as the Republic of Texas, Native American nations, and other unrecognized governments.
</item 86>

<item 87>
Stoney Creek Township, Randolph County, Indiana
Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
</item 87>

<item 88>
Falling Waters, West Virginia
Falling Waters is a census-designated place (CDP) on the Potomac River in Berkeley County, West Virginia. It is located along Williamsport Pike (US 11) north of
Martinsburg. According to the 2010 census, Falling Waters has a population of 876. An 1887 "Scientific American" article claimed that the first U.S. railroad
was built in Falling Waters in 1814.
</item 88>

<item 89>
Camp Defiance
The new camp, named Camp Defiance, was established December 17. Camp Defiance was located on the south side of Mine Creek and just barely inside the Kansas
border.
</item 89>

<item 90>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 90>

<item 91>
New Castle Northwest, Pennsylvania
New Castle Northwest is a census-designated place (CDP) in Lawrence County, Pennsylvania, United States. The population was 1,413 at the 2010 census.
</item 91>

<item 92>
WRLS-FM
WRLS-FM (92.3 FM) is a radio station licensed to serve the community of Hayward, Wisconsin, United States. The station's broadcast license is held by
Vacationland Broadcasting, Inc.
</item 92>

<item 93>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 93>

<item 94>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 94>

<item 95>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 95>

<item 96>
Wicimiczki
Wicimiczki () is a village in the administrative district of Gmina Płoty, within Gryfice County, West Pomeranian Voivodeship, in north-western Poland. It lies
approximately north-east of Płoty, south-east of Gryfice, and north-east of the regional capital Szczecin.
</item 96>

<item 97>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 97>

<item 98>
Zilwaukee, Michigan
Zilwaukee is a city in Saginaw County in the U.S. state of Michigan. The 2010 Census places the population at 1,658. The city is adjacent to and was created
from Zilwaukee Township. It is the home of the Zilwaukee Bridge.
</item 98>

<item 99>
Hillsboro, Wisconsin
Hillsboro is a city in Vernon County, Wisconsin, United States. The population was 1,417 at the 2010 census. The city is located within the Town of Hillsboro.
Hillsboro is known as the Czech Capital of Wisconsin.
</item 99>

<item 100>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 100>
=== END ITEM id=fb5b4b9cf56cdd89 ===

=== ITEM id=97d7d924fab9fd02 ===
Gold sentences and facts:
Sentence 0: The Pacific Ocean, the moisture - laden air above it, and the storms moving from it over the Oregon coast, are major factors in the state's precipitation patterns. As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply, cools, and loses moisture through condensation, which produces heavy rain. The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in these coastal mountains. At lower elevations along the coast, orographic precipitation is less intense but still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
  Fact 0.0: The Pacific Ocean, the moisture-laden air above it, and the storms moving from it over the Oregon coast are major factors in the state's precipitation patterns.
  Fact 0.1: As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply and cools.
  Fact 0.2: As humid ocean air rises over the Coast Range, it loses moisture through condensation, which produces heavy rain.
  Fact 0.3: The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in the coastal mountains.
  Fact 0.4: At lower elevations along the coast, orographic precipitation is less intense.
  Fact 0.5: At lower elevations along the coast, orographic precipitation still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
Sentence 1: Sandy High School (formerly known as Sandy Union High School) is a public high school in Sandy, Oregon, United States, established in 1917. Originally located in a two-story schoolhouse, the high school was given its own standalone brick structure, used now as Cedar Ridge Middle School, in 1923, to accommodate a growing student body as the Portland metropolitan area and surrounding cities expanded in population.
  Fact 1.0: Sandy High School, formerly known as Sandy Union High School, is a public high school in Sandy, Oregon, United States.
  Fact 1.1: Sandy High School was established in 1917.
  Fact 1.2: Sandy High School was originally located in a two-story schoolhouse.
  Fact 1.3: In 1923, Sandy High School was given its own standalone brick structure.
  Fact 1.4: The brick structure is now used as Cedar Ridge Middle School.
  Fact 1.5: The brick structure was given to accommodate a growing student body as the Portland metropolitan area and surrounding cities expanded in population.

Retrieved items:
<item 1>
Sandy High School
Sandy High School (formerly known as Sandy Union High School) is a public high school in Sandy, Oregon, United States, established in 1917. Originally located
in a two-story schoolhouse, the high school was given its own standalone brick structure, used now as Cedar Ridge Middle School, in 1923, to accommodate a
growing student body as the Portland metropolitan area and surrounding cities expanded in population.
</item 1>

<item 2>
Rio Linda High School
Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified
School District, and was formerly part of the Grant Unified School District.
</item 2>

<item 3>
Middletown High School (California)
Middletown High School (MHS) is a small public high school located in Middletown, California, United States. It is the only comprehensive high school in the
Middletown Unified School District.
</item 3>

<item 4>
Service High School
Robert Service High School is a public high school in Anchorage, Alaska. It had an enrollment of 1,779 students as of August 2, 2016. Serving grades 9 through
12, the school was named for the poet Robert W. Service. Part of the Anchorage School District, the school opened in 1971 and was the last of four high schools
built by the district (its lineal predecessor, the Anchorage Independent School District) within a decade. Service High originally operated as Service-Hanshew;
as was the case common within Anchorage during that time, junior and senior high schools shared a single building. Included in the case with other junior-senior
high schools in Anchorage, a separate structure was built to educate the junior student body and referred as Hanshew Middle School in the period of the 1980s
oil glut. This is located approximately two miles west of Service along the Lake Otis Parkway. The school completed a partial renovation in 2005. The official
school colors are green and gold, and its mascot is the cougar. Service High School's current principal is Frank Hauser.
</item 4>

<item 5>
Sierra Linda High School
Sierra Linda High School is a high school located in the west part of Phoenix, Arizona, USA, administered by the Tolleson Union High School District. It had
1,787 students as of October 1, 2013. It opened in 2008; due to facility issues, students attended the first semester of classes at La Joya Community High
School, then moved into the campus in January 2009. Students of the 2012 cohort were the first graduating class, with approximately 355 students.
</item 5>

<item 6>
Crestwood High School (Georgia)
Crestwood High School, on Colonel Drive (Dunwoody, Georgia, United States) in what is now known as Sandy Springs, opened in the Fall of 1972 to relieve
overcrowding at nearby Roswell High School and North Springs High School.
</item 6>

<item 7>
Del Campo High School
Del Campo High School Location Fair Oaks, California Information Type Public high school Established 1963 School district San Juan Unified School District
Principal Josh Gumacal Grades 9 to 12 Enrollment 1,803 (2014 - 15) Campus Suburban Color (s) Blue & Gold Team name Cougars Rivals Casa Roble High School, Bella
Vista High School Newspaper Roar Website Del Campo High School Online
</item 7>

<item 8>
Ashland Community High School
Ashland Community High School was located in Ashland, Maine, USA. It was part of Maine School Administrative District 32, or MSAD 32, which serves Ashland,
Garfield Plantation, Masardis, Oxbow, Portage Lake and Sheridan, Maine. There was a student population of 200 in school grades 7–12, with eighteen faculty
members as well as administrators, a counselor and three support personnel. The school had achieved accredited status with the New England Association of
Schools and Colleges.
</item 8>

<item 9>
Climate of Oregon
The Pacific Ocean, the moisture - laden air above it, and the storms moving from it over the Oregon coast, are major factors in the state's precipitation
patterns. As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply, cools, and loses moisture through condensation, which
produces heavy rain. The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in these coastal mountains. At lower
elevations along the coast, orographic precipitation is less intense but still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
</item 9>

<item 10>
Plymouth
Rainfall tends to be associated with Atlantic depressions or with convection. The Atlantic depressions are more vigorous in autumn and winter and most of the
rain which falls in those seasons in the south-west is from this source. Average annual rainfall is around 980 millimetres (39 in). November to March have the
highest mean wind speeds, with June to August having the lightest winds. The predominant wind direction is from the south-west.
</item 10>
=== END ITEM id=97d7d924fab9fd02 ===

=== ITEM id=917297b06498cf8a ===
Gold sentences and facts:
Sentence 0: Kimbrough Memorial Stadium is a stadium in Canyon, Texas. It is owned by Canyon Independent School District, and is primarily primarily used for American football. It is the home stadium for Canyon High School and Randall High School of Canyon Independent School District, and is the former home of West Texas A&M University. The stadium holds 20,000 people and was built in 1959. It was originally called Buffalo Bowl on Canyon Hill but was renamed Kimbrough Memorial Stadium in 1971 in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
  Fact 0.0: Kimbrough Memorial Stadium is a stadium in Canyon, Texas.
  Fact 0.1: Kimbrough Memorial Stadium is owned by Canyon Independent School District.
  Fact 0.2: Kimbrough Memorial Stadium is primarily used for American football.
  Fact 0.3: Kimbrough Memorial Stadium is the home stadium for Canyon High School.
  Fact 0.4: Kimbrough Memorial Stadium is the home stadium for Randall High School of Canyon Independent School District.
  Fact 0.5: Kimbrough Memorial Stadium is the former home of West Texas A&M University.
  Fact 0.6: Kimbrough Memorial Stadium holds 20,000 people.
  Fact 0.7: Kimbrough Memorial Stadium was built in 1959.
  Fact 0.8: Kimbrough Memorial Stadium was originally called Buffalo Bowl on Canyon Hill.
  Fact 0.9: Kimbrough Memorial Stadium was renamed in 1971.
  Fact 0.10: Kimbrough Memorial Stadium was renamed in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
Sentence 1: Canyon is a city in, and the county seat of, Randall County, Texas, United States. The population was 13,303 at the 2010 census. It is part of the Amarillo, Texas, metropolitan statistical area. Canyon is the home of West Texas A&M University and Panhandle–Plains Historical Museum, and the world-famous outdoor musical drama "Texas".
  Fact 1.0: Canyon is a city in Randall County, Texas, United States.
  Fact 1.1: Canyon is the county seat of Randall County, Texas.
  Fact 1.2: The population of Canyon was 13,303 at the 2010 census.
  Fact 1.3: Canyon is part of the Amarillo, Texas, metropolitan statistical area.
  Fact 1.4: Canyon is the home of West Texas A&M University.
  Fact 1.5: Canyon is the home of the Panhandle-Plains Historical Museum.
  Fact 1.6: Canyon is the home of the world-famous outdoor musical drama 'Texas'.

Retrieved items:
<item 1>
Cedar Springs, Texas
Cedar Springs is an unincorporated community in west Falls County, Texas, United States. It is located on Farm-to-market road #2027.
</item 1>

<item 2>
KNCH
KNCH (90.1 FM) is the National Public Radio station for the Concho Valley of west-central Texas. Licensed to San Angelo, it is owned by Texas Tech University
and operated out of Texas Tech's campus in Lubbock. However, it is branded as a separate station.
</item 2>

<item 3>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 3>

<item 4>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 4>

<item 5>
Canyon, Texas
Canyon is a city in, and the county seat of, Randall County, Texas, United States. The population was 13,303 at the 2010 census. It is part of the Amarillo,
Texas, metropolitan statistical area. Canyon is the home of West Texas A&M University and Panhandle–Plains Historical Museum, and the world-famous outdoor
musical drama "Texas".
</item 5>

<item 6>
Stoney Creek Township, Randolph County, Indiana
Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
</item 6>

<item 7>
Crawford High School (Texas)
Crawford High School is a 2A high school located in Crawford, Texas (USA). It is part of the Crawford Independent School District located in northwestern
McLennan County. In 2011, the school was rated "Recognized" by the Texas Education Agency.
</item 7>

<item 8>
Broken Bow Memorial Stadium
Historic Broken Bow Memorial Stadium has served as the home of the Broken Bow Savages, since it was constructed in 1936 by the National Youth Administration, a
part of the Works Progress Administration.
</item 8>

<item 9>
Karolyi Ranch
The USA Gymnastics National Team Training Center at Karolyi Ranch or simply Karolyi Ranch in unincorporated Walker County, Texas, southeast of Huntsville, was a
gymnastics camp facility which was the site of the main training center for the United States women's national gymnastics team, located 70 miles (110 km) north
of Houston within the Sam Houston National Forest. From 2001 to 2018, it was the USA Gymnastics' national training facility for women's artistic, trampoline,
and rhythmic gymnastics disciplines.
</item 9>

<item 10>
Kimbrough Memorial Stadium
Kimbrough Memorial Stadium is a stadium in Canyon, Texas. It is owned by Canyon Independent School District, and is primarily primarily used for American
football. It is the home stadium for Canyon High School and Randall High School of Canyon Independent School District, and is the former home of West Texas A&M
University. The stadium holds 20,000 people and was built in 1959. It was originally called Buffalo Bowl on Canyon Hill but was renamed Kimbrough Memorial
Stadium in 1971 in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
</item 10>
=== END ITEM id=917297b06498cf8a ===
