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

This file has 5 items.

=== ITEM id=09fdb787132abccb ===
Gold sentences and facts:
Sentence 0: Born in Dickson County, Tennessee, he later moved to Clarksville, Arkansas and established a law practice. He was admitted to the bar in 1841 and was one of the first attorneys in Johnson County. From 1853 to 1858 he was a circuit judge for the Fourth Judicial Circuit of Arkansas. In 1858 he served as a justice of the Arkansas Supreme Court, a position he resigned in 1860. Batson as a delegate to Arkansas Secession Convention prior to the Civil War in 1861 and voted for secession. During the American Civil War, he represented the First Congressional District of northwest Arkansas in the First Confederate Congress and the Second Confederate Congress House of Representatives. Batson defeated well known Arkansas politician Hugh French Thomason to win election in November 1861.
  Fact 0.0: Batson was born in Dickson County, Tennessee.
  Fact 0.1: Batson later moved to Clarksville, Arkansas.
  Fact 0.2: Batson established a law practice.
  Fact 0.3: Batson was admitted to the bar in 1841.
  Fact 0.4: Batson was one of the first attorneys in Johnson County.
  Fact 0.5: From 1853 to 1858, Batson was a circuit judge for the Fourth Judicial Circuit of Arkansas.
  Fact 0.6: In 1858, Batson served as a justice of the Arkansas Supreme Court.
  Fact 0.7: Batson resigned from the Arkansas Supreme Court position in 1860.
  Fact 0.8: Batson was a delegate to the Arkansas Secession Convention prior to the Civil War in 1861.
  Fact 0.9: Batson voted for secession.
  Fact 0.10: During the American Civil War, Batson represented the First Congressional District of northwest Arkansas in the First Confederate Congress.
  Fact 0.11: During the American Civil War, Batson represented the First Congressional District of northwest Arkansas in the Second Confederate Congress House of Representatives.
  Fact 0.12: Batson defeated Hugh French Thomason to win election in November 1861.
  Fact 0.13: Hugh French Thomason was a well known Arkansas politician.
Sentence 1: The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755 residents.
  Fact 1.0: The capital of Tennessee is Nashville.
  Fact 1.1: Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past.
  Fact 1.2: Memphis has the largest population of any city in the state.
  Fact 1.3: Nashville's 13-county metropolitan area has been the state's largest since c. 1990.
  Fact 1.4: Chattanooga and Knoxville are both in the eastern part of the state near the Great Smoky Mountains.
  Fact 1.5: Chattanooga and Knoxville each has approximately one-third of the population of Memphis or Nashville.
  Fact 1.6: The city of Clarksville is a fifth significant population center.
  Fact 1.7: Clarksville is some 45 miles (72 km) northwest of Nashville.
  Fact 1.8: Murfreesboro is the sixth-largest city in Tennessee.
  Fact 1.9: Murfreesboro consists of some 108,755 residents.

Retrieved items:
<item 1>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 1>

<item 2>
Batson, Texas
Batson is an unincorporated community located on State Highway 105 in southwestern Hardin County, Texas, United States. It is part of the Beaumont–Port Arthur
Metropolitan Statistical Area.
</item 2>

<item 3>
J. Percy Priest Dam
J. Percy Priest Dam is a dam in north central Tennessee at river mile 6.8 of the Stones River, a tributary of the Cumberland. It is located about ten miles
(16 km) east of downtown Nashville. The reservoir behind the dam is Percy Priest Lake. It is one of four major flood control reservoirs for the Cumberland; the
others being Wolf Creek Dam, Dale Hollow Dam, and Center Hill Dam.
</item 3>

<item 4>
Tennessee
Stretching west from the Blue Ridge for approximately 55 miles (89 km) is the Ridge and Valley region, in which numerous tributaries join to form the Tennessee
River in the Tennessee Valley. This area of Tennessee is covered by fertile valleys separated by wooded ridges, such as Bays Mountain and Clinch Mountain. The
western section of the Tennessee Valley, where the depressions become broader and the ridges become lower, is called the Great Valley. In this valley are
numerous towns and two of the region's three urban areas, Knoxville, the 3rd largest city in the state, and Chattanooga, the 4th largest city in the state. The
third urban area, the Tri-Cities, comprising Bristol, Johnson City, and Kingsport and their environs, is located to the northeast of Knoxville.
</item 4>

<item 5>
Catlettsburg, Tennessee
Catlettsburg is an unincorporated community in Sevier County, Tennessee, United States. It is accessible via Tennessee Route 66 and Tennessee Secondary Primary
Route 338, north of downtown Sevierville.
</item 5>

<item 6>
Nashville metropolitan area
The Mid-State Nashville - Davidson -- Murfreesboro -- Franklin, TN, Metropolitan Statistical Area Country United States State (s) Tennessee Largest city
Nashville Other cities Murfreesboro, Franklin Area Total 7,484 sq mi (19,380 km) Highest elevation 2,092 ft (638 m) Lowest elevation 359 ft (109 m) Population
(2016 est.) Total 1,865,298 Rank 36th in the U.S. Density 240 / sq mi (106 / km)
</item 6>

<item 7>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 7>

<item 8>
Arcadia, Tennessee
Arcadia is an unincorporated community located in Sullivan County, Tennessee, just outside Kingsport's eastern city limits. Arcadia, originally known as the
Reedy Creek Settlement, was one of the earliest settlements in present-day Tennessee. Daniel Boone's Wilderness Road ran through this community in 1775. Arcadia
is listed in the National Register of Historical Places which includes the Thomas Fain Plantation. Thomas Fain named his plantation "Arcadia" to which the
surrounding community became known. Arcadia is part of the Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the
Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the Tri-Cities region.
</item 8>

<item 9>
Nolensville, Tennessee
Nolensville is a town in Williamson County, Tennessee. The population was 5,861 at the 2010 census. It was established in 1797 by William Nolen, a veteran of
the American Revolutionary War. Located in Middle Tennessee, it is about 22 miles southeast of Nashville, Tennessee. The town was re-incorporated in 1996.
</item 9>

<item 10>
Felix Ives Batson
Born in Dickson County, Tennessee, he later moved to Clarksville, Arkansas and established a law practice. He was admitted to the bar in 1841 and was one of the
first attorneys in Johnson County. From 1853 to 1858 he was a circuit judge for the Fourth Judicial Circuit of Arkansas. In 1858 he served as a justice of the
Arkansas Supreme Court, a position he resigned in 1860. Batson as a delegate to Arkansas Secession Convention prior to the Civil War in 1861 and voted for
secession. During the American Civil War, he represented the First Congressional District of northwest Arkansas in the First Confederate Congress and the Second
Confederate Congress House of Representatives. Batson defeated well known Arkansas politician Hugh French Thomason to win election in November 1861.
</item 10>
=== END ITEM id=09fdb787132abccb ===

=== ITEM id=b0e34632545230a7 ===
Gold sentences and facts:
Sentence 0: Newport News is included in the Hampton Roads metropolitan area. It is at the southeastern end of the Virginia Peninsula, on the northern shore of the James River extending southeast from Skiffe's Creek along many miles of waterfront to the river's mouth at Newport News Point on the harbor of Hampton Roads. The area now known as Newport News was once a part of Warwick County. Warwick County was one of the eight original shires of Virginia, formed by the House of Burgesses in the British Colony of Virginia by order of King Charles I in 1634. The county was largely composed of farms and undeveloped land until almost 250 years later.
  Fact 0.0: Newport News is included in the Hampton Roads metropolitan area.
  Fact 0.1: Newport News is at the southeastern end of the Virginia Peninsula.
  Fact 0.2: Newport News is on the northern shore of the James River.
  Fact 0.3: The James River extends southeast from Skiffe's Creek along many miles of waterfront to the river's mouth at Newport News Point.
  Fact 0.4: Newport News Point is on the harbor of Hampton Roads.
  Fact 0.5: The area now known as Newport News was once a part of Warwick County.
  Fact 0.6: Warwick County was one of the eight original shires of Virginia.
  Fact 0.7: Warwick County was formed by the House of Burgesses in the British Colony of Virginia.
  Fact 0.8: Warwick County was formed by order of King Charles I in 1634.
  Fact 0.9: Warwick County was largely composed of farms and undeveloped land until almost 250 years later.
Sentence 1: Virginia has a total area of , including of water, making it the 35th-largest state by area. Virginia is bordered by Maryland and Washington, D.C. to the north and east; by the Atlantic Ocean to the east; by North Carolina to the south; by Tennessee to the southwest; by Kentucky to the west; and by West Virginia to the north and west. Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River. The southern border is defined as the 36° 30′ parallel north, though surveyor error led to deviations of as much as three arcminutes. The border with Tennessee was not settled until 1893, when their dispute was brought to the U.S. Supreme Court.
  Fact 1.0: Virginia has a total area, including water, making it the 35th-largest state by area.
  Fact 1.1: Virginia is bordered to the north and east by Maryland and Washington, D.C.
  Fact 1.2: Virginia is bordered to the east by the Atlantic Ocean.
  Fact 1.3: Virginia is bordered to the south by North Carolina.
  Fact 1.4: Virginia is bordered to the southwest by Tennessee.
  Fact 1.5: Virginia is bordered to the west by Kentucky.
  Fact 1.6: Virginia is bordered to the north and west by West Virginia.
  Fact 1.7: Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River.
  Fact 1.8: The southern border of Virginia is defined as the 36° 30′ parallel north.
  Fact 1.9: Surveyor error led to deviations in the southern border of as much as three arcminutes.
  Fact 1.10: The border with Tennessee was not settled until 1893.
  Fact 1.11: The border dispute with Tennessee was brought to the U.S. Supreme Court.
Sentence 2: Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to expand.
  Fact 2.0: Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland Basin, Hebrides, Outer Moray Firth and Denmark.
  Fact 2.1: The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras.
  Fact 2.2: Pangea began to rift around 200 million years ago.
  Fact 2.3: Pangea had three major phases of breakup.
  Fact 2.4: The first major phase of Pangea's breakup began in the Early - Middle Jurassic, taking place between North America and Africa.
  Fact 2.5: The second major phase of Pangea's breakup began in the Early Cretaceous.
  Fact 2.6: The South Atlantic Ocean opened around 140 million years ago as Africa separated from South America.
  Fact 2.7: About the same time, India separated from Antarctica and Australia, forming the central Indian Ocean.
  Fact 2.8: The final major phase of Pangea's breakup occurred in the early Cenozoic.
  Fact 2.9: In the final major phase of breakup, Laurentia separated from Eurasia.
  Fact 2.10: As the two plates broke free from each other, the Atlantic Ocean continued to expand.
Sentence 3: The Richmond area also has two railroad stations served by Amtrak. Each station receives regular service from north of Richmond including Washington, D.C., Philadelphia, and New York. The suburban Staples Mill Road Station is located on a major north-south freight line and receives all service to and from all points south including, Raleigh, Durham, Savannah, Newport News, Williamsburg and Florida. Richmond's only railway station located within the city limits, the historic Main Street Station, was renovated in 2004. As of 2010, the station only receives trains headed to and from Newport News and Williamsburg due to track layout. As a result, the Staples Mill Road station receives more trains and serves more passengers overall.
  Fact 3.0: The Richmond area has two railroad stations served by Amtrak.
  Fact 3.1: Each Richmond-area Amtrak station receives regular service from north of Richmond, including Washington, D.C., Philadelphia, and New York.
  Fact 3.2: The Staples Mill Road Station is suburban.
  Fact 3.3: The Staples Mill Road Station is located on a major north-south freight line.
  Fact 3.4: The Staples Mill Road Station receives all service to and from all points south, including Raleigh, Durham, Savannah, Newport News, Williamsburg and Florida.
  Fact 3.5: Main Street Station is Richmond's only railway station located within the city limits.
  Fact 3.6: Main Street Station is historic.
  Fact 3.7: Main Street Station was renovated in 2004.
  Fact 3.8: As of 2010, Main Street Station only receives trains headed to and from Newport News and Williamsburg.
  Fact 3.9: Main Street Station's track layout is the reason it only receives trains to and from Newport News and Williamsburg.
  Fact 3.10: As a result, the Staples Mill Road station receives more trains than Main Street Station.
  Fact 3.11: As a result, the Staples Mill Road station serves more passengers overall.

Retrieved items:
<item 1>
Metropolitan Avenue/Lorimer Street station
Metropolitan Avenue/Lorimer Street is an underground New York City Subway station complex shared by the BMT Canarsie Line and the IND Crosstown Line. Located in
the Williamsburg neighborhood of Brooklyn, the complex is served by the G and L trains at all times.
</item 1>

<item 2>
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 2>

<item 3>
Jones Point, New York
Jones Point is a hamlet located in the town of Stony Point in Rockland County in the state of New York, United States. Located north of Tomkins Cove; east of
Bear Mountain State Park; south of Iona Island; and west of the Hudson River. It is directly across the Hudson River from the city of Peekskill and lies at the
foot of Dunderberg Mountain.
</item 3>

<item 4>
New York City
New York City is located on one of the world's largest natural harbors, and the boroughs of Manhattan and Staten Island are (primarily) coterminous with islands
of the same names, while Queens and Brooklyn are located at the west end of the larger Long Island, and The Bronx is located at the southern tip of New York
State's mainland. This situation of boroughs separated by water led to the development of an extensive infrastructure of bridges and tunnels. Nearly all of the
city's major bridges and tunnels are notable, and several have broken or set records.
</item 4>

<item 5>
Shark River Inlet
The Shark River Inlet is an inlet that connects the Atlantic Ocean with the Shark River, located entirely in Monmouth County, New Jersey, United States. The
Shark River Inlet acts as a border between the towns of Belmar and Avon-by-the-Sea at the Atlantic Ocean. The Shark River Inlet is the only river inlet
exclusively in Monmouth County that drains directly into the Atlantic Ocean; the Shrewsbury and Navesink rivers drain into Sandy Hook Bay (part of the much
larger Lower New York Bay), and the Manasquan River is shared with Ocean County.
</item 5>

<item 6>
Oslo West Station
Oslo West Station () or Oslo V, is a former railway station located in Vika in Oslo, Norway. It was the terminus of the Drammen Line between 1872 and 1980,
until the Oslo Tunnel opened. The station remained in use until 1989, when all traffic was moved to the new Oslo Central Station. Until its closure it was the
main station for trains on the Sørland Line, the Drammen Line and the Vestfold Line. There was no passenger rail connection to Oslo Ø, the eastern station that
served the eastern lines and trains to Bergen. The only connection was the Oslo Port Line that went partially through some of the most trafficked streets in
Oslo.
</item 6>

<item 7>
Ocean City, New Jersey
Known as a family - oriented seaside resort, Ocean City has prohibited the sale of alcoholic beverages within its limits since its founding in 1879, offering
miles of guarded beaches, a boardwalk that stretches for 2.5 miles (4.0 km), and a downtown shopping and dining district.
</item 7>

<item 8>
Atlantic City, New Jersey
By 1878, because of the growing popularity of the city, one railroad line could no longer keep up with demand. Soon, the Philadelphia and Atlantic City Railway
was also constructed to transport tourists to Atlantic City. At this point massive hotels like The United States and Surf House, as well as smaller rooming
houses, had sprung up all over town. The United States Hotel took up a full city block between Atlantic, Pacific, Delaware, and Maryland Avenues. These hotels
were not only impressive in size, but featured the most updated amenities, and were considered quite luxurious for their time.
</item 8>

<item 9>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 9>

<item 10>
Richmond, Virginia
The Richmond area also has two railroad stations served by Amtrak. Each station receives regular service from north of Richmond including Washington, D.C.,
Philadelphia, and New York. The suburban Staples Mill Road Station is located on a major north-south freight line and receives all service to and from all
points south including, Raleigh, Durham, Savannah, Newport News, Williamsburg and Florida. Richmond's only railway station located within the city limits, the
historic Main Street Station, was renovated in 2004. As of 2010, the station only receives trains headed to and from Newport News and Williamsburg due to track
layout. As a result, the Staples Mill Road station receives more trains and serves more passengers overall.
</item 10>
=== END ITEM id=b0e34632545230a7 ===

=== ITEM id=f9f74221ffa11cd0 ===
Gold sentences and facts:
Sentence 0: "Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
  Fact 0.0: "Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen.
  Fact 0.1: "Never Gonna Fall in Love Again" was released as the second single from Carmen's self-titled debut solo album.
  Fact 0.2: "Never Gonna Fall in Love Again" peaked at number 11 on the US Billboard Hot 100 chart in June 1976.
  Fact 0.3: "Never Gonna Fall in Love Again" remained in the Top 40 for ten weeks.
  Fact 0.4: "Never Gonna Fall in Love Again" reached number one on the Billboard Easy Listening chart.
  Fact 0.5: In Canada, "Never Gonna Fall in Love Again" was a number-one hit on both charts.
Sentence 1: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 1.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina.
  Fact 1.1: Gold Hill is near the Cabarrus County line.
  Fact 1.2: Gold Hill is situated near the Yadkin River.
  Fact 1.3: Gold Hill is served by U.S. Highway 52 and Old Beatty Ford Road.
  Fact 1.4: Gold was found in Gold Hill, a small town outside Salisbury, in the 19th century.
Sentence 2: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 2.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States.
  Fact 2.1: The population of Cleveland was 871 at the 2010 census.
Sentence 3: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 3.0: The Definitive Collection is a 1997 greatest hits compilation album.
  Fact 3.1: The Definitive Collection compiles all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen.
  Fact 3.2: The Definitive Collection features five hits by the Raspberries.
  Fact 3.3: The Raspberries are a power pop group which Eric Carmen led in the early 1970s.
  Fact 3.4: The Definitive Collection contains Eric Carmen's versions of two major hits which he wrote for Shaun Cassidy.
  Fact 3.5: The Definitive Collection contains two popular songs from the movie "Dirty Dancing".
  Fact 3.6: The Definitive Collection contains Eric Carmen's greatest hit, "All By Myself".

Retrieved items:
<item 1>
Linndale, Ohio
Linndale is the smallest village in Cuyahoga County, Ohio, United States. It is landlocked, surrounded by the cities of Cleveland and Brooklyn. According to the
2010 census, the village achieved the second highest growth rate in Cuyahoga County: 53% as the population increased from 117 to 179, although the last house
was built in 1968 and there are only 37 residential addresses.
</item 1>

<item 2>
Claridon, Marion County, Ohio
Claridon is an unincorporated community in Marion County, Ohio, United States. Claridon is located on Ohio State Route 95, east of Marion, between Marion and
Mt. Gilead. The community is served by River Valley Local School District.
</item 2>

<item 3>
Falling Waters, West Virginia
Falling Waters is a census-designated place (CDP) on the Potomac River in Berkeley County, West Virginia. It is located along Williamsport Pike (US 11) north of
Martinsburg. According to the 2010 census, Falling Waters has a population of 876. An 1887 "Scientific American" article claimed that the first U.S. railroad
was built in Falling Waters in 1814.
</item 3>

<item 4>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 4>

<item 5>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 5>

<item 6>
Change of Heart (Eric Carmen album)
Change of Heart is a 1978 album by Eric Carmen. It was his third solo LP, and reached #137 on the "Billboard" album chart.
</item 6>

<item 7>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 7>

<item 8>
Cleveland, North Carolina
Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
</item 8>

<item 9>
Blooming Grove, Ohio
Blooming Grove is an unincorporated community in northeastern North Bloomfield Township, Morrow County, Ohio, United States. The community is located at the
junction of State Route 97 and Morrow County Road 20. The nearest city is Galion, Ohio, located to the northwest. Mount Gilead, the county seat of Morrow
County, is located southwest of Blooming Grove on State Route 61.
</item 9>

<item 10>
Lorain City School District
The Lorain City School District is a public school district serving the city of Lorain, Ohio, which is located 25 miles west of Cleveland. The district is the
tenth largest urban school district in the State of Ohio.
</item 10>
=== END ITEM id=f9f74221ffa11cd0 ===

=== ITEM id=9a36677d739ed29d ===
Gold sentences and facts:
Sentence 0: Baskin-Robbins is an American chain of ice cream and cake specialty shop restaurants. Based in Canton, Massachusetts, it was founded in 1945 by Burt Baskin and Irv Robbins in Glendale, California. It claims to be the world's largest chain of ice cream specialty stores, with 7,500 locations, including nearly 2,500 shops in the United States and over 5,000 in other countries as of December 28, 2013. Baskin-Robbins sells ice cream in nearly 50 countries.
  Fact 0.0: Baskin-Robbins is an American chain of ice cream and cake specialty shop restaurants.
  Fact 0.1: Baskin-Robbins is based in Canton, Massachusetts.
  Fact 0.2: Baskin-Robbins was founded in 1945 by Burt Baskin and Irv Robbins in Glendale, California.
  Fact 0.3: Baskin-Robbins claims to be the world's largest chain of ice cream specialty stores.
  Fact 0.4: Baskin-Robbins had 7,500 locations as of December 28, 2013.
  Fact 0.5: Baskin-Robbins had nearly 2,500 shops in the United States as of December 28, 2013.
  Fact 0.6: Baskin-Robbins had over 5,000 shops in other countries as of December 28, 2013.
  Fact 0.7: Baskin-Robbins sells ice cream in nearly 50 countries.
Sentence 1: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 1.0: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan.
  Fact 1.1: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 1.2: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 1.3: Brannan shouted "Gold! Gold! Gold from the American River!"
Sentence 2: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 2.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848.
  Fact 2.1: Sacramento was founded around an embarcadero.
  Fact 2.2: John Sutter, Sr. constructed the embarcadero a few years prior.
  Fact 2.3: The embarcadero was at the confluence of the American and Sacramento Rivers.
Sentence 3: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 3.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA.
  Fact 3.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 3.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 3.3: Rio Linda High School was formerly part of the Grant Unified School District.

Retrieved items:
<item 1>
Baskin, Louisiana
Baskin is a village in Franklin Parish, Louisiana, United States. The population was 254 at the 2010 census, up from 188 in 2000. Baskin is located north of the
parish seat of Winnsboro.
</item 1>

<item 2>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 2>

<item 3>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 3>

<item 4>
Baskin-Robbins Australia
Baskin-Robbins Australia is a wholly owned and operated subsidiary of Dunkin' Brands, the parent company of Baskin-Robbins and Dunkin' Donuts. Baskin-Robbins is
the global chain of ice cream parlors founded by Burt Baskin and Irv Robbins in 1945. There are now more than 6,700 Baskin-Robbins restaurants around the world.
</item 4>

<item 5>
Union Mill Complex
The Union Mill Complex, (also Bischoff's Chocolate Factory), is located at the junction of Milton Avenue (NY 50) and Prospect Street in Ballston Spa, New York,
United States. It is a complex of three late 19th-century brick buildings on a 4-acre (1.6 ha) lot, and the ruins of a dam.
</item 5>

<item 6>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 6>

<item 7>
Baskin-Robbins
Baskin-Robbins is an American chain of ice cream and cake specialty shop restaurants. Based in Canton, Massachusetts, it was founded in 1945 by Burt Baskin and
Irv Robbins in Glendale, California. It claims to be the world's largest chain of ice cream specialty stores, with 7,500 locations, including nearly 2,500 shops
in the United States and over 5,000 in other countries as of December 28, 2013. Baskin-Robbins sells ice cream in nearly 50 countries.
</item 7>

<item 8>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 8>

<item 9>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 9>

<item 10>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 10>
=== END ITEM id=9a36677d739ed29d ===

=== ITEM id=a39a5393648f3fa4 ===
Gold sentences and facts:
Sentence 0: Born in Kuala Lumpur, Malaysia, Chan is of Chinese descent and moved to Perth, Australia with his family when he was only 5 years old. He entered medical school at the University of Western Australia, but Chan continued to pursue the creative arts, studying ballet, contemporary dance, and jazz dance at the Western Australian Academy of Performing Arts. After graduating, he obtained his Fellowship in General Practice and worked as a General Practitioner for a few years before gaining a place in the renowned National Institute of Dramatic Art (NIDA) in Sydney (other graduates include: Mel Gibson, Cate Blanchett, Judy Davis, Baz Luhrmann and Hugo Weaving) where he obtained a Bachelor of Dramatic Arts in Acting. He is the co-founder of the Production Company "BananaMana Films" along with Christian Lee. Chan currently resides in Singapore.
  Fact 0.0: Chan was born in Kuala Lumpur, Malaysia.
  Fact 0.1: Chan is of Chinese descent.
  Fact 0.2: Chan moved to Perth, Australia with his family when he was only 5 years old.
  Fact 0.3: Chan entered medical school at the University of Western Australia.
  Fact 0.4: Chan continued to pursue the creative arts while in medical school.
  Fact 0.5: Chan studied ballet, contemporary dance, and jazz dance at the Western Australian Academy of Performing Arts.
  Fact 0.6: After graduating, Chan obtained his Fellowship in General Practice.
  Fact 0.7: Chan worked as a General Practitioner for a few years.
  Fact 0.8: Chan gained a place in the National Institute of Dramatic Art (NIDA) in Sydney.
  Fact 0.9: NIDA is renowned.
  Fact 0.10: Other NIDA graduates include Mel Gibson, Cate Blanchett, Judy Davis, Baz Luhrmann and Hugo Weaving.
  Fact 0.11: Chan obtained a Bachelor of Dramatic Arts in Acting at NIDA.
  Fact 0.12: Chan is the co-founder of the production company 'BananaMana Films'.
  Fact 0.13: Chan co-founded BananaMana Films along with Christian Lee.
  Fact 0.14: Chan currently resides in Singapore.
Sentence 1: Pocahontas is a 1995 American animated musical romantic drama film produced by Walt Disney Feature Animation for Walt Disney Pictures, the 33rd Disney animated feature film. Directed by Mike Gabriel and Eric Goldberg, the film is inspired by the Native American woman Pocahontas, and portrays a fictionalized account of her historical encounter with Englishman John Smith and the Jamestown settlers that arrived from the Virginia Company. The voice cast stars Irene Bedard and Mel Gibson as Pocahontas and Smith, respectively, with David Ogden Stiers, Russell Means, Christian Bale, Billy Connolly, and Linda Hunt. The musical score was written by Alan Menken, with songs written by Menken and lyricist Stephen Schwartz.
  Fact 1.0: Pocahontas is a 1995 American animated musical romantic drama film.
  Fact 1.1: Pocahontas was produced by Walt Disney Feature Animation for Walt Disney Pictures.
  Fact 1.2: Pocahontas is the 33rd Disney animated feature film.
  Fact 1.3: Pocahontas was directed by Mike Gabriel and Eric Goldberg.
  Fact 1.4: Pocahontas is inspired by the Native American woman Pocahontas.
  Fact 1.5: Pocahontas portrays a fictionalized account of her historical encounter with Englishman John Smith.
  Fact 1.6: Pocahontas portrays a fictionalized account of her historical encounter with the Jamestown settlers that arrived from the Virginia Company.
  Fact 1.7: Irene Bedard voices Pocahontas.
  Fact 1.8: Mel Gibson voices John Smith.
  Fact 1.9: The voice cast includes David Ogden Stiers, Russell Means, Christian Bale, Billy Connolly and Linda Hunt.
  Fact 1.10: The musical score was written by Alan Menken.
  Fact 1.11: The songs were written by Alan Menken and lyricist Stephen Schwartz.

Retrieved items:
<item 1>
Pocahontas (1995 film)
In the Powhatan tribe in Tsenacommacah, North America, Pocahontas, the daughter of Chief Powhatan, fears being possibly wed to Kocoum, a brave warrior whom she
sees as too serious for her own free - spirited personality. Powhatan gives Pocahontas her mother's necklace as a present. Pocahontas, along with her friends,
the raccoon Meeko and hummingbird Flit, visit Grandmother Willow, a spiritual talking willow tree, and speaks of a dream involving a spinning arrow, and her
confusion regarding what her path in life should be. Grandmother Willow then alerts Pocahontas to the arriving English.
</item 1>

<item 2>
Will Smith
Smith was born on September 25, 1968 in Philadelphia, Pennsylvania, to Caroline (Bright), a Philadelphia school board administrator, and Willard Carroll Smith
Sr., a U.S. Air Force veteran and refrigeration engineer. He grew up in West Philadelphia's Wynnefield neighborhood, and was raised Baptist. He has an elder
sister named Pamela and two younger siblings, twins Harry and Ellen. Smith attended Our Lady of Lourdes, a private Catholic elementary school in Philadelphia.
His parents separated when he was 13, but did not actually divorce until around 2000.Smith attended Overbrook High School. While it has been widely reported
that Smith turned down a scholarship to attend the Massachusetts Institute of Technology (MIT), he never applied to college because he "wanted to rap." Smith
says he was admitted to a "pre-engineering [summer] program" at MIT for high school students, but he did not attend. According to Smith, "My mother, who worked
for the School Board of Philadelphia, had a friend who was the admissions officer at MIT. I had pretty high SAT scores and they needed black kids, so I probably
could have gotten in. But I had no intention of going to college."
</item 2>

<item 3>
Pocahontas (1995 film)
Pocahontas is a 1995 American animated musical romantic drama film produced by Walt Disney Feature Animation for Walt Disney Pictures, the 33rd Disney animated
feature film. Directed by Mike Gabriel and Eric Goldberg, the film is inspired by the Native American woman Pocahontas, and portrays a fictionalized account of
her historical encounter with Englishman John Smith and the Jamestown settlers that arrived from the Virginia Company. The voice cast stars Irene Bedard and Mel
Gibson as Pocahontas and Smith, respectively, with David Ogden Stiers, Russell Means, Christian Bale, Billy Connolly, and Linda Hunt. The musical score was
written by Alan Menken, with songs written by Menken and lyricist Stephen Schwartz.
</item 3>

<item 4>
Jason Keng-Kwin Chan
Born in Kuala Lumpur, Malaysia, Chan is of Chinese descent and moved to Perth, Australia with his family when he was only 5 years old. He entered medical school
at the University of Western Australia, but Chan continued to pursue the creative arts, studying ballet, contemporary dance, and jazz dance at the Western
Australian Academy of Performing Arts. After graduating, he obtained his Fellowship in General Practice and worked as a General Practitioner for a few years
before gaining a place in the renowned National Institute of Dramatic Art (NIDA) in Sydney (other graduates include: Mel Gibson, Cate Blanchett, Judy Davis, Baz
Luhrmann and Hugo Weaving) where he obtained a Bachelor of Dramatic Arts in Acting. He is the co-founder of the Production Company "BananaMana Films" along with
Christian Lee. Chan currently resides in Singapore.
</item 4>

<item 5>
John de Lancie
John de Lancie (born March 20, 1948) is an American actor, comedian, director, producer, writer, singer, musician, and voice artist, best known for his role as
Q in Star Trek: The Next Generation (1987 -- 94), Star Trek: Deep Space Nine (1993 -- 99), and Star Trek: Voyager (1995 -- 2001) and the voice of Discord in My
Little Pony: Friendship Is Magic (2010 -- present).
</item 5>

<item 6>
Patrick Stewart
In the 1980s, Stewart began working in American television and film, with roles such as Captain Jean - Luc Picard in Star Trek: The Next Generation and its
successor films, as Professor Charles Xavier in the X-Men series of superhero movies, the lead of the Starz TV series Blunt Talk, and voice roles such as CIA
Deputy Director Avery Bullock in American Dad! and the poo emoji in The Emoji Movie. Having remained with the Royal Shakespeare Company, in 2008 Stewart played
King Claudius in Hamlet on the West End and won a second Olivier Award.
</item 6>

<item 7>
Sterling Holloway
Sterling Price Holloway Jr. (January 4, 1905 -- November 22, 1992) was an American character actor and voice actor who appeared in over 100 films and 40
television shows. He was also a voice actor for The Walt Disney Company, well known for his distinctive tenor voice, and served as the original voice of the
title character in Walt Disney's Winnie the Pooh.
</item 7>

<item 8>
Pocahontas (1995 film)
Mel Gibson as John Smith, the love interest of Pocahontas. He is the only settler in Jamestown willing to befriend the natives due to his love for Pocahontas
and acceptance of other cultures. John Pomeroy served as the supervising animator for John Smith.
</item 8>

<item 9>
Jack Clay
A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 -
1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 -
1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director
for eight years.
</item 9>

<item 10>
Nicolle Dickson
Nicolle Dickson was born on 29 January 1969 in Sydney, New South Wales, Australia and grew up in the suburb of Bass Hill with her family. As a child, she was a
member of the children's theatre company 'Keane Kids'. Having achieved her Higher School Certificate at the end of 1986, Nicolle enrolled at Sydney College of
the Arts in Balmain (later to become part of the University of Sydney) to study a BA degree in Visual Arts, majoring in photography.
</item 10>
=== END ITEM id=a39a5393648f3fa4 ===
