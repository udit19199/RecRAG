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

=== ITEM id=99c38252333bb4b1 ===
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
Homewood, South Carolina
Homewood is a small unincorporated community in Horry County, South Carolina, United States, just north of Conway in the northeastern part of the state.
Homewood is located at the junction of South Carolina Highway 319 and U.S. Highway 701. There is an elementary school in the community. Many of the inhabitants
make a living from family farms, growing tobacco, corn, soybeans, and tomatoes.
</item 1>

<item 2>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 2>

<item 3>
KAGH-FM
KAGH-FM (104.9 FM, "Today's Country 104.9") is a radio station licensed to serve Crossett, Arkansas, United States. The station is owned by Crossett Radio and
licensed to Peggy S. Medlin's Ashley County Broadcasters, Inc.
</item 3>

<item 4>
Khimki Basketball Center
Khimki Basketball Center, or Khimki Basketball Center of Moscow Region, is an indoor sporting arena that is located in Khimki, Moscow Region, Russia. The total
seating capacity of the arena for basketball games is 5,025, which includes the arena's lounge areas. The arena's regular fan seating capacity is 4,000. It is
the home arena of the VTB United League professional basketball club Khimki Moscow Region. The arena can also be used to host concerts.
</item 4>

<item 5>
Kempegowda International Airport
Kempegowda International Airport (IATA: BLR, ICAO: VOBL) is an international airport serving Bangalore, the capital of the Indian state of Karnataka. Spread
over 4,000 acres (1,600 ha), it is located about 40 kilometres (25 mi) north of the city near the village of Devanahalli. It is owned and operated by Bangalore
International Airport Limited (BIAL), a public -- private consortium. The airport opened in May 2008 as an alternative to increased congestion at HAL Airport,
the original primary commercial airport serving the city. It is named after Kempe Gowda I, the founder of Bangalore. Kempegowda International Airport became
Karnataka's first fully solar powered airport developed by CleanMax Solar.
</item 5>

<item 6>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 6>

<item 7>
Daejeon Hanbat Baseball Stadium
The Daejeon Hanbat Baseball Stadium, also known as the Hanwha Life Insurance Eagles Park due to sponsorship reasons, is a baseball park in Daejeon, South Korea.
The stadium is located in southern skirt of Daejeon, vicinity of Daejeon Station. Located in Daejeon Hanbat Sports Complex with other main sports facilities in
Daejeon, it is currently used as home of Hanwha Eagles of Korea Professional Baseball League.
</item 7>

<item 8>
Durham Bulls
The Durham Bulls are a professional minor league baseball team that currently plays in the International League. The Bulls play their home games at Durham Bulls
Athletic Park in the downtown area of Durham, North Carolina. Durham Bulls Athletic Park is often called the "DBAP" or "D-Bap". The Bulls are the Triple-A
affiliate of the Tampa Bay Rays. Established in 1902 as the Durham Tobacconists and disbanded many times over the years, the Bulls became internationally famous
following the release of the 1988 movie "Bull Durham" starring Kevin Costner, Tim Robbins, and Susan Sarandon.
</item 8>

<item 9>
Mount Olive, Bradley County, Arkansas
Mount Olive is an unincorporated community in Bradley County, Arkansas, United States. It is the location of (or is the nearest community to) Mt. Olive
Rosenwald School, which is located on Bradley Rd. 45 and is listed on the National Register of Historic Places.
</item 9>

<item 10>
Trammels, Missouri City, Texas
Trammels was an unincorporated area near State Highway 6 in eastern Fort Bend County. The one-time community was annexed by the municipality of Missouri City, a
Houston suburb. Trammels was located fourteen miles northeast of Richmond at the junction of a graded and drained road and Texas State Highway 6.
</item 10>

<item 11>
Lambeau Field
Lambeau Field is an outdoor athletic stadium in the north central United States, located in Green Bay, Wisconsin. The home field of the Green Bay Packers of the
National Football League (NFL), it opened in 1957 as City Stadium, replacing the original City Stadium at East High School as the Packers' home field.
Informally known as New City Stadium for its first eight seasons, it was renamed in August 1965 in memory of Packers founder, player, and long-time head coach,
Curly Lambeau, who had died two months earlier.
</item 11>

<item 12>
Ted Wright Stadium
Ted Wright Stadium is a 13,500-seat multi-purpose stadium in Savannah, Georgia. The facility is located on the campus of Savannah State University and is named
in honor of Theodore Wright who served as the Tiger's head football coach from 1947-1949.
</item 12>

<item 13>
Borough House Plantation
Borough House Plantation, also known as Borough House, Hillcrest Plantation and Anderson Place, is an historic plantation on South Carolina Highway 261, north
of its intersection with U.S. Route 76/US Route 378 in Stateburg, in the High Hills of Santee near Sumter, South Carolina. A National Historic Landmark, the
plantation is noted as the largest assemblage of high-style pisé (rammed earth) structures in the United States. The main house and six buildings on the
plantation were built using this technique, beginning in 1821. The plantation is also notable as the home of Confederate Army General Richard H. Anderson.
</item 13>

<item 14>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 14>

<item 15>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 15>

<item 16>
LaBelle Municipal Airport
LaBelle Municipal Airport is a public-use airport located south of the central business district of the city of LaBelle in Hendry County, Florida, United
States. The airport is publicly owned.
</item 16>

<item 17>
Kimbrough Memorial Stadium
Kimbrough Memorial Stadium is a stadium in Canyon, Texas. It is owned by Canyon Independent School District, and is primarily primarily used for American
football. It is the home stadium for Canyon High School and Randall High School of Canyon Independent School District, and is the former home of West Texas A&M
University. The stadium holds 20,000 people and was built in 1959. It was originally called Buffalo Bowl on Canyon Hill but was renamed Kimbrough Memorial
Stadium in 1971 in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
</item 17>

<item 18>
Blue Springs, Missouri
Blue Springs is a city located in the U.S. state of Missouri and within Jackson County. Blue Springs is located 19 miles (31 km) east of downtown Kansas City,
Missouri and is the eighth largest city in the Kansas City Metropolitan Area. As of the 2010 United States Census the population was 52,575, tying it for 10th
largest city in the state of Missouri with St. Peters. In 2010, CNN / Money Magazine ranked Blue Springs 49th on its list of the 100 Best Places to Live in the
United States.
</item 18>

<item 19>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 19>

<item 20>
Kendall Green, Pompano Beach, Florida
Kendall Green was a census-designated place (CDP) in Broward County, Florida, United States, and is now a neighborhood of Pompano Beach, Florida. The population
was 3,084 at the 2000 census.
</item 20>

<item 21>
Broward Correctional Institution
The Broward Correctional Institution (BCI) was a correctional facility located in the former Country Estates CDP and in Southwest Ranches, Florida, operated by
the Florida Department of Corrections. The Region IV Correctional Facility Office is located on the grounds of Broward Correctional Institution in the former
Country Estates CDP. The prison was in proximity to Pembroke Pines. It was located along Sheridan Street, near U.S. Route 27.
</item 21>

<item 22>
Fort Meade National Cemetery
Fort Meade National Cemetery is a United States National Cemetery located near the city of Sturgis in Meade County, South Dakota. Administered by the United
States Department of Veterans Affairs, it encompasses . It is maintained by Black Hills National Cemetery.
</item 22>

<item 23>
Mammoth, Missouri
Mammoth is an unincorporated community in Ozark County, Missouri, United States. Mammoth is located along Missouri Route T south-southeast of Gainesville.
Mammoth is situated on the confluence of the Possum Walk Creek flowing into Lick Creek. The mouth of Little Creek is located northwest of Mammoth on Lick Creek.
</item 23>

<item 24>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 24>

<item 25>
Reese Court
Reese Court is a 6,000-seat multi-purpose arena in Cheney, Washington, on the campus of Eastern Washington University. It is home to the EWU Eagles basketball
team and replaced Eastern Washington Fieldhouse in 1975. It was the host venue of the 2004 Big Sky Conference men's basketball tournament, and is located
southwest of the football stadium, Roos Field.
</item 25>

<item 26>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 26>

<item 27>
Franklinton Elementary School (North Carolina)
Franklinton Elementary School is a public school for primary education located in Franklinton, North Carolina, United States. The multi-building complex was
originally known as B.F. Person-Albion High School, which had educated African-American students, before schools were fully integrated in 1969. This school
currently serves pre-kindergarten through 5th grade for students residing in the Franklinton area.
</item 27>

<item 28>
Peace Center
The Peace Center is a performing arts center located in Greenville, South Carolina. It is composed of a concert hall, theater, and amphitheatre. It is located
adjacent to Falls Park. It hosts over 300 events each year, including classical music, Broadway shows, and appearances by popular artists such as David
Copperfield.
</item 28>

<item 29>
Theebine railway station
Theebine railway station (formerly Kilkivan Junction) is a closed railway station on the North Coast railway line of Queensland, Australia at Theebine. Slightly
south of the railway station is the junction between the main North Coast line and the Kingaroy branch, which continues into west Queensland. It is also the
junction for the Dickabram line.
</item 29>

<item 30>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 30>

<item 31>
Broken Bow Memorial Stadium
Historic Broken Bow Memorial Stadium has served as the home of the Broken Bow Savages, since it was constructed in 1936 by the National Youth Administration, a
part of the Works Progress Administration.
</item 31>

<item 32>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team of the Pac - 12 Conference. It is also the temporary home of
the Los Angeles Rams of the National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim,
and is serving as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood. The facility had a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL. USC, which operates and
manages the Coliseum, began a major renovation of the stadium in early 2018. During the renovation project the seating capacity will be 78,467. Once USC
completes the renovation in 2019, the seating capacity will be 77,500.
</item 32>

<item 33>
KAPE
KAPE (1550 AM, "Cape Radio 1550") is an American radio station licensed to serve the community of Cape Girardeau, Missouri. The station is owned by Withers
Broadcasting and the broadcast license is held by Withers Broadcasting Company of Missouri, LLC.
</item 33>

<item 34>
PK Park
PK Park is named after former Oregon athletic director Pat Kilkenny, whose donations helped to fund the stadium. Designed by sport architect DLR Group, PK Park
has 3,000 fixed seats in the main seating bowl and a total capacity of 4,000 spectators. Fan amenities include a video board, landscaped areas for hospitality,
a tiered party plaza called "Fowl Territory", a picnic plaza, and eight upper level suites. It is located just east of Autzen Stadium; the baseball park was
built on the northeast section of the football stadium's parking lot.
</item 34>

<item 35>
West Mineral, Kansas
West Mineral is a city in Cherokee County, Kansas, United States. It is the home of Big Brutus, the second largest electric shovel in the world. As of the 2010
census, the city population was 185.
</item 35>

<item 36>
Estádio do Arruda
Estádio José do Rego Maciel, also known as Estádio do Arruda, is a multi-purpose stadium in Recife, Brazil. It is currently used mostly for football matches.
The stadium was built in 1972 and is able to hold 60,044 spectators. Estádio do Arruda is owned by Santa Cruz Futebol Clube. The stadium is named after José do
Rego Maciel, who was Recife's mayor between 1952 and 1955.
</item 36>

<item 37>
Mecklenburg County, North Carolina
Mecklenburg County is a county located on the border in the southwestern part of the state of North Carolina, in the United States. As of the 2010 census, the
population was 919,628. It increased to 1,034,070 as of the 2015 estimate, making it the most populous county in North Carolina and the first county in the
Carolinas to surpass 1 million in population. Its county seat and largest city is Charlotte.
</item 37>

<item 38>
Roaring Creek, North Carolina
Roaring Creek is an unincorporated community in Avery County, North Carolina, United States. The community was named after Roaring Creek, which flows in the
area. The community is located along US 19-E, between the communities of Frank and Plumtree.
</item 38>

<item 39>
Bowling Green Ballpark
Bowling Green Ballpark was designed by architectural firm DLR Group. The outfield wall in Bowling Green Ballpark is unique in that it is concave in right-center
because of the shape of a pre-existing road behind the field. The large video board in right-center includes a 16-foot by 32-foot video screen. Embedded in the
left field wall is a 6-foot by 68-foot LED display board, behind which is a picnic area. There are two grass lawn seating areas- one in left-center and one at
the right field line. The kids play area boasts an inflatable customized with the Hot Rods' logo, a carousel, and a playground. The Reinhart Club is a bar
located on suite level directly behind home plate. Also on the suite level are 10 suites, the Hall of Fame suite, and a party deck, The Coca-Cola Deck.
</item 39>

<item 40>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 40>

<item 41>
Veterans Memorial Soccer Complex
Hoops Family Field at Veterans Memorial Soccer Complex is a 1,006-capacity soccer-specific stadium in Huntington, West Virginia where it is the home of Marshall
University's men and women soccer teams. It was built on the former site of the Veterans Memorial Fieldhouse, which was demolished in order to build the
stadium. An inaugural double-header took place on August 23, 2013. The men's team held a scrimmage against Marshall alumni from past years resulting in a 2–0
victory. The women's team faced the Campbell University Fighting Camels and won 3–0.
</item 41>

<item 42>
Cold Brook Dam
Cold Brook Dam is a dam in Fall River County, South Dakota in the southwestern part of the state, south of the Black Hills.
</item 42>

<item 43>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 43>

<item 44>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team, and as the temporary home of the Los Angeles Rams of the
National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim, California, and is serving
as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood, California. The facility has a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL.
</item 44>

<item 45>
Rwang Pam Stadium
Rwang Pam Stadium is a multi-use stadium in Jos, Nigeria. It is used mostly for football matches and is the home stadium of Jos teams JUTH F.C., Plateau United
and Mighty Jets. The stadium has a capacity of 15,000 spectators.
</item 45>

<item 46>
Bowling Green, Missouri
As of the census of 2000, there were 3,260 people, 1,290 households, and 798 families residing in the city. The population density was 1,677.0 people per square
mile (648.8/km²). There were 1,420 housing units at an average density of 730.5 per square mile (282.6/km²). The racial makeup of the city was 90.64% White,
7.67% African American, 0.12% Native American, 0.18% Asian, 0.21% from other races, and 1.17% from two or more races. Hispanic or Latino of any race were 0.74%
of the population.
</item 46>

<item 47>
KCC Corporation
KCC Corporation (renamed from Kumkang Korea Chemicals Co., Ltd. on February 25, 2005) is a Korean chemical and auto parts manufacturer, headquartered in Seoul,
South Korea.
</item 47>

<item 48>
Pohang Baseball Stadium
Pohang Baseball Stadium is a baseball stadium in Pohang, South Korea. The stadium is currently being used as a second home of the KBO League team Samsung Lions.
</item 48>

<item 49>
Clay Center Township, Clay County, Kansas
Clay Center Township is a township in Clay County, Kansas, USA. As of the 2000 census, its population was 368.
</item 49>

<item 50>
Missouri Western State University
Missouri Western State University was founded in 1915 as a two-year institution called St. Joseph Junior College and held courses in the original location of
Central High School at 13th and Patee. In 1933 when Central High School moved to its current location the junior college relocated to the Robidoux Polytechnic
High School building at 10th Street between Edmond and Charles. In 1917 it adopted the Griffon as its mascot.
</item 50>
=== END ITEM id=99c38252333bb4b1 ===

=== ITEM id=2b5947ab58a3ff71 ===
Gold sentences and facts:
Sentence 0: Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States. The population was 8,207 at the 2010 census.
  Fact 0.0: Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States.
  Fact 0.1: The population of Fort Mitchell was 8,207 at the 2010 census.
Sentence 1: Snappy Tomato Pizza is a pizza chain that started in Fort Mitchell, Kentucky, and has over 60 locations nationwide. Its headquarters are in Burlington, Kentucky. The chain specializes in pizza, but also serves calzones, hoagies, salads, pasta, dessert and appetizers.
  Fact 1.0: Snappy Tomato Pizza is a pizza chain that started in Fort Mitchell, Kentucky.
  Fact 1.1: Snappy Tomato Pizza has over 60 locations nationwide.
  Fact 1.2: Snappy Tomato Pizza's headquarters are in Burlington, Kentucky.
  Fact 1.3: The Snappy Tomato Pizza chain specializes in pizza.
  Fact 1.4: The Snappy Tomato Pizza chain also serves calzones, hoagies, salads, pasta, dessert and appetizers.

Retrieved items:
<item 1>
Little Caesars
Little Caesar Enterprises Inc. (doing business as Little Caesars) is the third - largest pizza chain in the United States, behind Pizza Hut and Domino's Pizza.
It operates and franchises pizza restaurants in the United States and internationally in Asia, the Middle East, Australia, Canada, Latin America and the
Caribbean. The company was founded in 1959 and is based in Detroit, Michigan, headquartered in the Fox Theatre building in Downtown. Little Caesar Enterprises,
Inc. operates as a subsidiary of Ilitch Holdings, Inc.
</item 1>

<item 2>
El Pollo Loco
El Pollo Loco, Inc. is a restaurant chain based in the United States, specializing in Mexican - style grilled chicken. Restaurant service consists of: dine -
in, take - out, with some locations offering drive through options. The company is headquartered in Costa Mesa, California and operates over 400 (as of March
2014) company - owned and franchised restaurants in the Southwestern United States. ``El Pollo Loco ''is Spanish for`` The Crazy Chicken''.
</item 2>

<item 3>
Crabtree, Quebec
Crabtree is a municipality in the Lanaudière region of Quebec, Canada, part of the Joliette Regional County Municipality. It is located along the Ouareau River,
a right tributary of the L'Assomption River.
</item 3>

<item 4>
Jimmy John's
Jimmy John's Franchise, LLC Type Privately held company Founded 1983; 34 years ago (1983) Founder Jimmy John Liautaud Headquarters Champaign, Illinois, United
States Number of locations 2,630 (December 2016) Key people James North (CEO) Owner Jimmy John Liautaud, Roark Capital Group Website jimmyjohns.com
</item 4>

<item 5>
Pizza Man
Pizza Man is a 1991 comedy film starring Bill Maher and Annabelle Gurwitch; written and directed by J.F. Lawton who was credited in the film as J.D. Athens. The
film received a PG-13 rating by the MPAA.
</item 5>

<item 6>
Lompico, California
Lompico is a census-designated place (CDP) in Santa Cruz County, California. Lompico sits at an elevation of . Lompico shares the 95018 ZIP code with Felton.
Lompico was founded in 1927. It is in area code 831. The 2010 United States census reported Lompico's population was 1,137.
</item 6>

<item 7>
John C. Sharp House
The John C. Sharp House, located off Utah 36 in Vernon, Utah, is an Italianate house that was built in 1888.
</item 7>

<item 8>
Jucy Lucy
A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger that has the cheese inside the meat patty instead of on top, resulting in a melted core of cheese within the
patty. Two bars in Minneapolis claim to be the inventor of the burger, though other bars and restaurants have created their own interpretations on the style.
</item 8>

<item 9>
Lime Kiln Valley AVA
The Lime Kiln Valley AVA is an American Viticultural Area located in the larger Cienega Valley AVA in San Benito County, California. This appellation spans and
was granted AVA status in 1982. The soil in the region is composed of foundations of limestone and dolomite with sandy, gravelly loam above. The area has a wide
diurnal temperature variation of up to , with daytime temperatures in to range during the summer growing seasons. The AVA is home to old vine Mourvedre
plantings.
</item 9>

<item 10>
NCH Healthcare System
The NCH Healthcare System is a not-for-profit, multi-facility healthcare system located in Naples, Florida, United States. The anchor of the system is the two
hospitals (referred to as the NCH Healthcare System – Downtown Naples Hospital Campus, and the NCH Healthcare System – North Naples Hospital Campus) with a
total of 681 beds. The system operates walk-in centers and outpatient rehabilitation facilities in Naples, North Naples, Marco Island, and Bonita Springs.
Naples Diagnostic Imaging Center is an affiliate of the system. The system had 32,746 admissions, 89,189 Emergency department visits, 4,291 births, 477 open
heart surgeries, 9,493 wellness members, 566 community physicians, and 3,200 employee colleagues.
</item 10>

<item 11>
Ramapo, New York
Ramapo is a town in Rockland County, New York, United States. It was originally formed as New Hampstead, in 1791, and became Ramapo in 1828. It shares its name
with the Ramapo River. As of the 2010 census, Ramapo had a total population of 126,595. If Ramapo were incorporated as a city, it would be the sixth-largest
city in the state of New York.
</item 11>

<item 12>
Tamiami, Florida
Tamiami is a census-designated place (CDP) in Miami-Dade County, Florida, United States. The population was 55,271 at the 2010 census.
</item 12>

<item 13>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 13>

<item 14>
North Abington Township, Lackawanna County, Pennsylvania
North Abington Township is a township in Lackawanna County, Pennsylvania, United States. It is located approximately north of Scranton, Pennsylvania, and is
located in the growing suburban area known as the "Abingtons". North Abington is also approximately north of Clarks Summit and borders Waverly Township and
Dalton Borough to the south, as well as Benton Township to the north. The population was 703 at the 2010 census.
</item 14>

<item 15>
Bridge in Clinton Township
Bridge in Clinton Township is a historic Pratt through truss bridge located in Clinton Township, Venango County, Pennsylvania. It was built by the Smith Bridge
Company of Toledo, Ohio in 1887. It measures and crosses the Scrubgrass Creek.
</item 15>

<item 16>
Solana, Florida
Solana is an unincorporated community and census-designated place (CDP) in Charlotte County, Florida, United States. The population was 742 at the 2010 census.
It is part of the Punta Gorda, Florida Metropolitan Statistical Area.
</item 16>

<item 17>
Alamo, Tennessee
Alamo is a town in Crockett County, Tennessee. Its population was 2,461 at the time of the 2010 U.S. Census. Alamo, for historical reasons, is the county seat
of Crockett County (see Davy Crockett and the Alamo). Alamo is located in the central part of West Tennessee, about 30 miles from the Mississippi River.
</item 17>

<item 18>
Zephyrhills North, Florida
Zephyrhills North is a census-designated place (CDP) in Pasco County, Florida, United States. The population was 2,544 at the 2000 census.
</item 18>

<item 19>
Milio's Sandwiches
Milio's Sandwiches (formerly Big Mike's Super Subs) is a United States restaurant chain that mainly sells submarine sandwiches. The chain was founded in
Madison, Wisconsin by Mike Liautaud. in 1989. The company has 35 locations throughout Wisconsin, Minnesota, and Iowa The company headquarters are located in
Middleton, Wisconsin. Milio's was First Place in Madison Magazine's Best of Madison 2017 for Best Sandwich Spot and has been recognized for its community
involvement.
</item 19>

<item 20>
Hammertown, Ontario
Hammertown is a community located in the township of King, in Ontario, Canada, near the intersection of the 12th concession and 17th sideroad. It was once a
small hamlet which had a general store, blacksmith shop, a schoolhouse, and a post office. People who live in Hammertown provision most of their goods and
services from Nobleton, Bolton or Schomberg.
</item 20>

<item 21>
Papa John's Pizza
The Papa John's restaurant was founded in 1984 when ``Papa ''John Schnatter knocked out a broom closet in the back of his father's tavern, Mick's Lounge, in
Jeffersonville, Indiana. He then sold his 1971 Camaro Z28 to purchase US $1,600 worth of used pizza equipment and began selling pizzas to the tavern's customers
out of the converted closet. His pizzas proved sufficiently popular that a year later he moved into an adjoining space. Dipping sauce specifically for pizza was
invented by Papa John's Pizza that same year, and has since become popular when eating pizza, especially the crust. The company went public in 1993. A year
later it had 500 stores, and by 1997 it had opened 1,500 stores. In 2009, Schnatter reacquired the Camaro back after offering a reward of $250,000 for the car.
</item 21>

<item 22>
PizzaExpress
PizzaExpress was floated on the London Stock Exchange in 1993 with franchises opening across the UK. UK franchises were then bought back en masse in 1996. TDR
Capital and Capricorn Associates then bought the company in 2003 turning it private again. In 2005, PizzaExpress floated on the London Stock Exchange, as part
of the Gondola Holdings PLC. It was then bought by private equity group Cinven as the Gondola Group in 2007. On 12 July 2014 it was announced that Chinese group
Hony Capital had bought PizzaExpress for £900m.
</item 22>

<item 23>
Pizza Hut
Pizza Hut is an American restaurant chain and international franchise founded in 1958 by Dan and Frank Carney. The company is known for its Italian - American
cuisine menu including pizza and pasta, as well as side dishes and desserts. Pizza Hut has over 16,000 locations worldwide as of 2015, and is a subsidiary of
Yum! Brands, Inc., one of the world's largest restaurant companies.
</item 23>

<item 24>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 24>

<item 25>
Little Crooked Run
Little Crooked Run is a tributary of Tomhicken Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North
Union Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. The
main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pottsville Formation and the main soil is the Hazleton soil.
</item 25>

<item 26>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 26>

<item 27>
Thompsonville, Kansas
Thompsonville is an unincorporated community in Jefferson County, Kansas, United States. It was established in 1851 by a group of Mormon settlers who refused to
follow the main group led by Brigham Young into the Salt Lake Valley of Utah. Among those settlers was Emily Trask Cutler, one of the plural wives of Heber C.
Kimball, counselor to Young and daughter of John Alpheus Cutler, who founded the Cutlerite sect at Manti, Iowa while en route with the main body to the Salt
Lake Valley.
</item 27>

<item 28>
Chumak (company)
Chumak () is a Swedish-Ukrainian food processing company located in Kakhovka, Kherson Oblast. It is today one of Ukraine's biggest food processing companies and
has commercial offices in Kiev, Minsk and Moscow. Among its products are ketchup, mayonnaise, pasta, salad dressings, cooking sauces, canned vegetables,
marinated vegetables, tomato juice and sunflower oil. Chumak is the largest tomato processing company in Central and Eastern Europe. The company currently
(2010) employs about 1200 people and has a revenue of about 48 million Euros.
</item 28>

<item 29>
List of counties in Florida
There are 67 counties in the state of Florida. It became a territory of the U.S. in 1821 with two counties complementing the provincial divisions retained as a
Spanish territory: Escambia to the west and St. Johns to the east, divided by the Suwannee River. All of the other counties were apportioned from these two
original counties. Florida became the 27th U.S. state in 1845, and its last county was created in 1925 with the formation of Gilchrist County from a segment of
Alachua County. Florida's counties are subdivisions of the state government. In 1968, counties gained the power to develop their own charters. All but two of
Florida's county seats are incorporated municipalities. The exceptions are Crawfordville, county seat of rural Wakulla County, and East Naples, located outside
Naples city limits in Collier County.
</item 29>

<item 30>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 30>

<item 31>
Squinzano
Squinzano (Salentino: ) is a town and "comune" in the province of Lecce in the Apulia region of south-east Italy. It is the twelfth-most populous city in the
province of Lecce.
</item 31>

<item 32>
Pinellas County, Florida
Pinellas County is a county located in the state of Florida. As of the 2010 census, the population was 916,542. The county is part of the Tampa -- St.
Petersburg -- Clearwater, Florida Metropolitan Statistical Area. Clearwater is the county seat, and St. Petersburg is the largest city.
</item 32>

<item 33>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 33>

<item 34>
Snoma Finnish Cemetery
The Snoma Finnish Cemetery is a cemetery located about 3.5 miles southeast of Fruitdale, in Butte County, South Dakota, United States. In 1885, a small Finnish
community called Snoma was founded nearby, and the residents built the cemetery. It was added to the National Register of Historical Places on November 13,
1985.
</item 34>

<item 35>
Uncle Maddio's Pizza Joint
Uncle Maddio's Pizza Joint is a fast casual restaurant chain serving pizzas, salads and sandwiches with its headquarters in Atlanta, Georgia, United States.
</item 35>

<item 36>
Kendall Green, Pompano Beach, Florida
Kendall Green was a census-designated place (CDP) in Broward County, Florida, United States, and is now a neighborhood of Pompano Beach, Florida. The population
was 3,084 at the 2000 census.
</item 36>

<item 37>
Clements, California
Clements is an unincorporated community in San Joaquin County, California, United States. Clements is located on California State Route 12 and California State
Route 88 east-northeast of Lodi. Although it is unincorporated, Clements has a post office with ZIP code 95227.
</item 37>

<item 38>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 38>

<item 39>
New Haven, Connecticut
New Haven's greatest culinary claim to fame may be its pizza, which has been claimed to be among the best in the country, or even in the world. New Haven-style
pizza, called "apizza" (pronounced ah-BEETS, [aˈpitts] in the original Italian dialect), made its debut at the iconic Frank Pepe Pizzeria Napoletana (known as
Pepe's) in 1925. Apizza is baked in coal- or wood-fired brick ovens, and is notable for its thin crust. Apizza may be red (with a tomato-based sauce) or white
(with a sauce of garlic and olive oil), and pies ordered "plain" are made without the otherwise customary mozzarella cheese (originally smoked mozzarella, known
as "scamorza" in Italian). A white clam pie is a well-known specialty of the restaurants on Wooster Street in the Little Italy section of New Haven, including
Pepe's and Sally's Apizza (which opened in 1938). Modern Apizza on State Street, which opened in 1934, is also well-known.
</item 39>

<item 40>
2010 United States tomato shortage
The 2010 United States tomato shortage was a shortage of tomatoes in the United States between March and April 2010 caused by unseasonably cold weather in
Florida in January 2010 which destroyed 60-70% of the state's tomato crop. There was also a shortage of tomatoes over the new year holiday, caused by the
Californian harvest finishing before the Florida harvest began.
</item 40>

<item 41>
McCormack, Minnesota
McCormack is an unorganized territory in Saint Louis County, Minnesota, United States; located near Hibbing and Balkan Township. The population was 237 at the
2000 census.
</item 41>

<item 42>
Sicilian pizza
Sicilian pizza is pizza prepared in a manner that originated in Sicily, Italy. Sicilian pizza is also known as "sfincione" or focaccia with toppings. In the
United States, the phrase "Sicilian pizza" is often synonymous with thick-crust pizza derived from the Sicilian "sfincione" .This type of pizza became a popular
dish in western Sicily by the mid-19th century and was the type of pizza usually consumed in Sicily until the 1860s. The version with tomatoes was not available
prior to the 17th century. It eventually reached North America in a slightly altered form, with thicker crust and a rectangular shape.
</item 42>

<item 43>
El Pollo Loco
El Pollo Loco is the name of two independent restaurant chains that are controlled by different companies, El Pollo Loco, Inc. and El Pollo Loco, S.A. de C.V.
Both companies specialize in Mexican - style grilled chicken and were founded by Juan Francisco Ochoa. Ochoa established the first El Pollo Loco restaurant in
Guasave, Sinaloa, Mexico, in the mid-1970s, and then expanded his chain into the United States in 1980. Ochoa then sold his U.S. restaurants in 1983, which
became El Pollo Loco, Inc., while keeping the ones in Mexico, which became El Pollo Loco, S.A. de C.V. Both companies have since occupied non-overlapping global
territories, and have offered different fare.
</item 43>

<item 44>
Zilwaukee, Michigan
Zilwaukee is a city in Saginaw County in the U.S. state of Michigan. The 2010 Census places the population at 1,658. The city is adjacent to and was created
from Zilwaukee Township. It is the home of the Zilwaukee Bridge.
</item 44>

<item 45>
Snappy Tomato Pizza
Snappy Tomato Pizza is a pizza chain that started in Fort Mitchell, Kentucky, and has over 60 locations nationwide. Its headquarters are in Burlington,
Kentucky. The chain specializes in pizza, but also serves calzones, hoagies, salads, pasta, dessert and appetizers.
</item 45>

<item 46>
Quincy, Florida
Quincy is a city in Gadsden County, Florida, United States. The population was 7,972 at the 2010 census, up from 6,982 at the 2000 census. It is the county seat
of Gadsden County. Quincy is part of the Tallahassee, Florida Metropolitan Statistical Area.
</item 46>

<item 47>
Jet's Pizza
Jet's America, Inc. (doing business as Jet's Pizza) is an American pizza franchise restaurant. It was founded in 1978 in Sterling Heights, Michigan, and
operates primarily in the state of Michigan.
</item 47>

<item 48>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 48>

<item 49>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 49>

<item 50>
Spry Fox
Spry Fox is a video game producing company headquartered in Seattle, United States, that was founded in 2010 by David Edery and Daniel Cook. The company
produced the games Triple Town, a freemium strategy puzzle game with city-building game elements for social networks and mobile devices; Steambirds, a strategy
flying game for mobile devices; Road Not Taken, a roguelike puzzle game; and co-created Realm of the Mad God with Wild Shadow Studios. When Wild Shadow Studios
was acquired by Kabam in June 2012, Spry Fox sold its stake in the game to Kabam as part of the deal.
</item 50>
=== END ITEM id=2b5947ab58a3ff71 ===

=== ITEM id=4ee9821b219badf1 ===
Gold sentences and facts:
Sentence 0: In recent years, Nanjing has been developing its economy, commerce, industry, as well as city construction. In 2013 the city's GDP was RMB 801 billion (3rd in Jiangsu), and GDP per capita(current price) was RMB 98,174(US$16041), a 11 percent increase from 2012. The average urban resident's disposable income was RMB 36,200, while the average rural resident's net income was RMB 14,513. The registered urban unemployment rate was 3.02 percent, lower than the national average (4.3 percent). Nanjing's Gross Domestic Product ranked 12th in 2013 in China, and its overall competence ranked 6th in mainland and 8th including Taiwan and Hong Kong in 2009.
  Fact 0.0: Nanjing has been developing its economy in recent years.
  Fact 0.1: Nanjing has been developing its commerce in recent years.
  Fact 0.2: Nanjing has been developing its industry in recent years.
  Fact 0.3: Nanjing has been developing its city construction in recent years.
Sentence 1: The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the Karmapa:
  Fact 1.0: Nanjing's GDP in 2013 was RMB 801 billion.
  Fact 1.1: Nanjing's GDP in 2013 ranked 3rd in Jiangsu.
  Fact 1.2: Nanjing's GDP per capita (current price) in 2013 was RMB 98,174 (US$16041).
  Fact 1.3: Nanjing's GDP per capita (current price) rose 11 percent from 2012 to 2013.
Sentence 2: During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions from him.
  Fact 2.0: The average urban resident's disposable income in Nanjing was RMB 36,200.
  Fact 2.1: The average rural resident's net income in Nanjing was RMB 14,513.
  Fact 2.2: Nanjing's registered urban unemployment rate was 3.02 percent.
  Fact 2.3: Nanjing's registered urban unemployment rate was lower than the national average of 4.3 percent.
  Fact 2.4: Nanjing's Gross Domestic Product ranked 12th in China in 2013.
  Fact 2.5: Nanjing's overall competence ranked 6th in mainland China in 2009.
  Fact 2.6: Nanjing's overall competence ranked 8th including Taiwan and Hong Kong in 2009.

Retrieved items:
<item 1>
Sino-Tibetan relations during the Ming dynasty
Throughout the following month, the Yongle Emperor and his court showered the Karmapa with presents. At Linggu Temple in Nanjing, he presided over the religious
ceremonies for the Yongle Emperor's deceased parents, while twenty-two days of his stay were marked by religious miracles that were recorded in five languages
on a gigantic scroll that bore the Emperor's seal. During his stay in Nanjing, Deshin Shekpa was bestowed the title "Great Treasure Prince of Dharma" by the
Yongle Emperor. Elliot Sperling asserts that the Yongle Emperor, in bestowing Deshin Shekpa with the title of "King" and praising his mystical abilities and
miracles, was trying to build an alliance with the Karmapa as the Mongols had with the Sakya lamas, but Deshin Shekpa rejected the Yongle Emperor's offer. In
fact, this was the same title that Kublai Khan had offered the Sakya Phagpa lama, but Deshin Shekpa persuaded the Yongle Emperor to grant the title to religious
leaders of other Tibetan Buddhist sects.
</item 1>

<item 2>
Sino-Tibetan relations during the Ming dynasty
Shih-Shan Henry Tsai writes that the Yongle Emperor sent his eunuch Yang Sanbao into Tibet in 1413 to gain the allegiance of various Tibetan princes, while the
Yongle Emperor paid a small fortune in return gifts for tributes in order to maintain the loyalty of neighboring vassal states such as Nepal and Tibet. However,
Van Praag states that Tibetan rulers upheld their own separate relations with the kingdoms of Nepal and Kashmir, and at times "engaged in armed confrontation
with them."
</item 2>

<item 3>
Sino-Tibetan relations during the Ming dynasty
The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written
after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the
Karmapa:
</item 3>

<item 4>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 4>

<item 5>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 5>

<item 6>
Sino-Tibetan relations during the Ming dynasty
During the reign of the Jiajing Emperor (r. 1521–1567), the native Chinese ideology of Daoism was fully sponsored at the Ming court, while Tibetan Vajrayana and
even Chinese Buddhism were ignored or suppressed. Even the History of Ming states that the Tibetan lamas discontinued their trips to Ming China and its court at
this point. Grand Secretary Yang Tinghe under Jiajing was determined to break the eunuch influence at court which typified the Zhengde era, an example being the
costly escort of the eunuch Liu Yun as described above in his failed mission to Tibet. The court eunuchs were in favor of expanding and building new commercial
ties with foreign countries such as Portugal, which Zhengde deemed permissible since he had an affinity for foreign and exotic people.
</item 6>

<item 7>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 7>

<item 8>
Sino-Tibetan relations during the Ming dynasty
A. Tom Grunfeld says that Tsongkhapa claimed ill health in his refusal to appear at the Ming court, while Rossabi adds that Tsongkhapa cited the "length and
arduousness of the journey" to China as another reason not to make an appearance. This first request by the Ming was made in 1407, but the Ming court sent
another embassy in 1413, this one led by the eunuch Hou Xian (候顯; fl. 1403–1427), which was again refused by Tsongkhapa. Rossabi writes that Tsongkhapa did not
want to entirely alienate the Ming court, so he sent his disciple Chosrje Shākya Yeshes to Nanjing in 1414 on his behalf, and upon his arrival in 1415 the
Yongle Emperor bestowed upon him the title of "State Teacher"—the same title earlier awarded the Phagmodrupa ruler of Tibet. The Xuande Emperor (r.
</item 8>

<item 9>
Sino-Tibetan relations during the Ming dynasty
In order to seek out the Karmapa, the Yongle Emperor dispatched his eunuch Hou Xian and the Buddhist monk Zhi Guang (d. 1435) to Tibet. Traveling to Lhasa
either through Qinghai or via the Silk Road to Khotan, Hou Xian and Zhi Guang did not return to Nanjing until 1407.
</item 9>

<item 10>
History of the Ming dynasty
After lying dormant and dilapidated for decades, the Grand Canal was restored under the Yongle Emperor's rule from 1411 -- 1415. The impetus for restoring the
canal was to solve the perennial problem of shipping grain north to Beijing. Shipping the annual 4,000,000 shi (one shi is equal to 107 liters) was made
difficult with an inefficient system of shipping grain through the East China Sea or by several different inland canals that necessitated the transferring of
grain onto several different barge types in the process, including shallow and deep - water barges. William Atwell quotes Ming dynasty sources that state the
amount of collected tax grain was actually 30 million shi (93 million bushels), much larger than what Brook notes. The Yongle Emperor commissioned some 165,000
workers to dredge the canal bed in western Shandong and built a series of fifteen canal locks. The reopening of the Grand Canal had implications for Nanjing as
well, as it was surpassed by the well - positioned city of Suzhou as the paramount commercial center of China.
</item 10>

<item 11>
Sino-Tibetan relations during the Ming dynasty
The Ming dynasty granted titles to lamas of schools such as the Karmapa Kargyu, but the latter had previously declined Mongol invitations to receive titles.
When the Ming Yongle Emperor invited Je Tsongkhapa (1357–1419), founder of the Gelug school, to come to the Ming court and pay tribute, the latter declined.
Wang and Nyima write that this was due to old age and physical weakness, and also because of efforts being made to build three major monasteries. Chen Qingying
states that Tsongkhapa wrote a letter to decline the Emperor's invitation, and in this reply, Tsongkhapa wrote:
</item 11>

<item 12>
Sino-Tibetan relations during the Ming dynasty
As evident in his imperial edicts, the Hongwu Emperor was well aware of the Buddhist link between Tibet and China and wanted to foster it. Rolpe Dorje, 4th
Karmapa Lama (1340–1383) rejected the Hongwu Emperor's invitation, although he did send some disciples as envoys to the court in Nanjing. The Hongwu Emperor
also entrusted his guru Zongluo, one of many Buddhist monks at court, to head a religious mission into Tibet in 1378–1382 in order to obtain Buddhist texts.
</item 12>

<item 13>
1989 Tiananmen Square protests
Party and government leaders Name Position (s) in 1989 Deng Xiaoping Chairman of the Central Military Commission; de facto ``paramount leader ''Chen Yun
Chairman of the CPC Central Advisory Commission Zhao Ziyang General Secretary of the Communist Party of China First Vice-Chairman of the Central Military
Commission Li Peng Premier of the People's Republic of China Qiao Shi Secretary of the CPC Central Commission for Discipline Inspection Secretary of the CPC
Political and Legislative Affairs Committee Hu Qili First Secretary of the Secretariat of the Communist Party Yao Yilin First Vice Premier of the People's
Republic of China Yang Shangkun President of the People's Republic of China Vice-Chairman of the Central Military Commission Li Xiannian Chairman of the
Conference National Committee Wan Li Chairman of the Congress Standing Committee Wang Zhen Vice President of the People's Republic of China Jiang Zemin
Communist Party Shanghai Municipal Secretary Li Ximing Communist Party Beijing Municipal Secretary Zhu Rongji Mayor of Shanghai Chen Xitong Mayor of Beijing Hu
Jintao Communist Party Tibet Regional Secretary Wen Jiabao Chief of the General Office of the Communist Party of China Bold text indicates membership in the
Politburo Standing Committee Italics text indicates Great Eminent Officials
</item 13>

<item 14>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 14>

<item 15>
Qing dynasty
In the wake of these external defeats, the Guangxu Emperor initiated the Hundred Days' Reform of 1898. Newer, more radical advisers such as Kang Youwei were
given positions of influence. The emperor issued a series of edicts and plans were made to reorganize the bureaucracy, restructure the school system, and
appoint new officials. Opposition from the bureaucracy was immediate and intense. Although she had been involved in the initial reforms, the empress dowager
stepped in to call them off, arrested and executed several reformers, and took over day-to-day control of policy. Yet many of the plans stayed in place, and the
goals of reform were implanted.
</item 15>

<item 16>
One-child policy
Although the fertility rate began to decline, the Chinese government observed the global debate over a possible overpopulation catastrophe suggested by
organizations such as Club of Rome and Sierra Club. While visiting Europe in 1979, one of the top Chinese officials, Song Jian, read two influential books of
the movement, The Limits to Growth and A Blueprint for Survival. With a group of mathematicians, Song determined the correct population of China to be 700
million. A plan was prepared to reduce China's population to the desired level by 2080, with the one - child policy as one of the main instruments of social
engineering. In spite of some criticism inside the party, the plan (also referred to as the Family Planning Policy) was officially adopted in 1979. The plan
called for families to have one child each in order to curb a then - surging population and limit the demands for water and other resources, as well as to
alleviate social, economic, and environmental problems in China. The policy was formally implemented as a temporary measure on September 18, 1980.
</item 16>

<item 17>
Sino-Tibetan relations during the Ming dynasty
During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that
the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin
Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma
Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement
made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions
from him.
</item 17>

<item 18>
Gao Wei
In 565, with astrological signs indicating that the imperial position should be changed, Emperor Wucheng's favored officials He Shikai and Zu Ting, wanting to
ingratiate themselves with Empress Hu and Gao Wei as well, suggested that Emperor Wucheng avoid the ill fortune by passing the throne to Gao Wei. Emperor
Wucheng agreed, and Gao Wei, at age eight, became emperor, although Emperor Wucheng, carrying the title of "Taishang Huang" (retired emperor), retained the
actual powers. Emperor Wucheng created Gao Wei's wife Crown Princess Hulü empress.
</item 18>

<item 19>
Sino-Tibetan relations during the Ming dynasty
In his usurpation of the throne from the Jianwen Emperor (r. 1398–1402), the Yongle Emperor was aided by the Buddhist monk Yao Guangxiao, and like his father,
the Hongwu Emperor, the Yongle Emperor was "well-disposed towards Buddhism", claims Rossabi. On March 10, 1403, the Yongle Emperor invited Deshin Shekpa, 5th
Karmapa Lama (1384–1415), to his court, even though the fourth Karmapa had rejected the invitation of the Hongwu Emperor. A Tibetan translation in the 16th
century preserves the letter of the Yongle Emperor, which the Association for Asian Studies notes is polite and complimentary towards the Karmapa. The letter of
invitation reads,
</item 19>

<item 20>
Nanjing
In recent years, Nanjing has been developing its economy, commerce, industry, as well as city construction. In 2013 the city's GDP was RMB 801 billion (3rd in
Jiangsu), and GDP per capita(current price) was RMB 98,174(US$16041), a 11 percent increase from 2012. The average urban resident's disposable income was RMB
36,200, while the average rural resident's net income was RMB 14,513. The registered urban unemployment rate was 3.02 percent, lower than the national average
(4.3 percent). Nanjing's Gross Domestic Product ranked 12th in 2013 in China, and its overall competence ranked 6th in mainland and 8th including Taiwan and
Hong Kong in 2009.
</item 20>
=== END ITEM id=4ee9821b219badf1 ===
