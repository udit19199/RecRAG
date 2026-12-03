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

=== ITEM id=1f7404281c8fe7db ===
Gold sentences and facts:
Sentence 0: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 0.0: Charles Mingus was born in Nogales, Arizona.
  Fact 0.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 0.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 0.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 0.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 0.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 0.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 0.7: Charles Mingus's ancestors included German American, African American, and Native American people.
Sentence 1: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 1.0: The race was revived by the Verizon IndyCar Series in 2016 after a hiatus of eleven years.
  Fact 1.1: The race was held on Saturday night under the lights.
  Fact 1.2: Phoenix is long considered a popular Indy car track.
  Fact 1.3: Phoenix has a rich history of open wheel races.
  Fact 1.4: Phoenix's open wheel races include a spectacular crash involving Johnny Rutherford in 1980.
  Fact 1.5: Phoenix's open wheel races include the final career victory for Indy legend Mario Andretti in 1993.
Sentence 2: A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
  Fact 2.0: A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus.
  Fact 2.1: Despite its title, the album A Modern Jazz Symposium of Music and Poetry does not contain any poetry.
  Fact 2.2: 'Scenes in the City' includes narration performed by Mel Stewart.
  Fact 2.3: The narration in 'Scenes in the City' was written by actor Lonne Elder with assistance from Langston Hughes.
  Fact 2.4: The composition 'Duke's Choice' re-appears, in updated form, as 'I X Love' on the 1963 album 'Mingus Mingus Mingus Mingus Mingus'.
  Fact 2.5: 'Nouroog', 'Duke's Choice' and 'Slippers' form the basis of the suite 'Open Letter to Duke' on 'Mingus Ah Um'.
Sentence 3: Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the 50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
  Fact 3.0: Arizona (Navajo: Hoozdo Hahoodzo; O'odham: Alĭ ṣonak) is a state in the southwestern region of the United States.
  Fact 3.1: Arizona is also part of the Western and the Mountain states.
  Fact 3.2: Arizona is the sixth largest and the 14th most populous of the 50 states.
  Fact 3.3: Arizona's capital and largest city is Phoenix.
  Fact 3.4: Arizona shares the Four Corners region with Utah, Colorado, and New Mexico.
  Fact 3.5: Arizona's other neighboring states are Nevada and California to the west.
  Fact 3.6: Arizona's other neighboring states are the Mexican states of Sonora and Baja California to the south and southwest.

Retrieved items:
<item 1>
The Black Saint and the Sinner Lady
The Black Saint and the Sinner Lady is a studio album by American jazz musician Charles Mingus, released on Impulse! Records in 1963. The album consists of a
single continuous composition—partially written as a ballet—divided into four tracks and six movements.
</item 1>

<item 2>
Oh Yeah (Charles Mingus album)
Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on
three of the cuts and playing piano throughout.
</item 2>

<item 3>
A Modern Jazz Symposium of Music and Poetry
A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in
the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's
Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the
basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
</item 3>

<item 4>
Mingus Three
Mingus Three (also referred to as Trio) is an album by American bassist, composer and bandleader Charles Mingus with pianist Hampton Hawes and drummer Dannie
Richmond which was recorded in 1957 and first released on the Jubilee label.
</item 4>

<item 5>
Charles Mingus
Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los
Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United
States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German
American, African American, and Native American.
</item 5>

<item 6>
Mingus Plays Piano
Mingus Plays Piano is a 1963 solo jazz album by Charles Mingus. The album is notable for Mingus's departure from his usual role as composer and double-bassist
in ensemble recordings, instead playing piano without any additional musicians.
</item 6>

<item 7>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 7>

<item 8>
Jazz Portraits: Mingus in Wonderland
Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus recorded in 1959 and released on the United Artists label. The
original release was titled Jazz Portraits and a subsequent edition titled Wonderland.
</item 8>

<item 9>
The Jazz Experiments of Charlie Mingus
The Jazz Experiments of Charlie Mingus is an album by jazz bassist and composer Charles Mingus released on the Bethlehem label. The album is a compilation of
tracks originally released by Period Records as two 10-inch LP's entitled Jazzical Moods and co-credited to John LaPorta.
</item 9>

<item 10>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 10>
=== END ITEM id=1f7404281c8fe7db ===

=== ITEM id=f29711bb480a664b ===
Gold sentences and facts:
Sentence 0: Born in Ocala, Florida, Hampton is the youngest of five children of a dentist father and a professional model mother. After graduating high school, Hampton enrolled at Stetson University to pursue a career in law. While in school he not only joined Sigma Nu fraternity (Delta Mu chapter), but caught onto acting. After college he married his current wife Jennifer and the two moved to Los Angeles where they currently reside.
  Fact 0.0: Hampton was born in Ocala, Florida.
  Fact 0.1: Hampton is the youngest of five children.
  Fact 0.2: Hampton's father is a dentist.
  Fact 0.3: Hampton's mother is a professional model.
  Fact 0.4: After graduating high school, Hampton enrolled at Stetson University to pursue a career in law.
  Fact 0.5: While in school, Hampton joined Sigma Nu fraternity (Delta Mu chapter).
  Fact 0.6: While in school, Hampton caught onto acting.
  Fact 0.7: After college, Hampton married his current wife Jennifer.
  Fact 0.8: After college, Hampton and his wife Jennifer moved to Los Angeles.
  Fact 0.9: Hampton and his wife Jennifer currently reside in Los Angeles.
Sentence 1: Ocala (/ oʊ ˈkælə / oh - KAL - ə) is a city located in Northern Florida. As of the 2013 census, its population, estimated by the United States Census Bureau, was 57,468, making it the 45th most populated city in Florida.
  Fact 1.0: Ocala is a city located in Northern Florida.
  Fact 1.1: As of the 2013 census, Ocala's population, estimated by the United States Census Bureau, was 57,468.
  Fact 1.2: Ocala is the 45th most populated city in Florida.

Retrieved items:
<item 1>
Batson, Texas
Batson is an unincorporated community located on State Highway 105 in southwestern Hardin County, Texas, United States. It is part of the Beaumont–Port Arthur
Metropolitan Statistical Area.
</item 1>

<item 2>
Princeton, Florida
Princeton is a census-designated place (CDP) and unincorporated community in Miami-Dade County, Florida, United States. The population was 22,038 at the 2010
census.
</item 2>

<item 3>
List of counties in Florida
There are 67 counties in the state of Florida. It became a territory of the U.S. in 1821 with two counties complementing the provincial divisions retained as a
Spanish territory: Escambia to the west and St. Johns to the east, divided by the Suwannee River. All of the other counties were apportioned from these two
original counties. Florida became the 27th U.S. state in 1845, and its last county was created in 1925 with the formation of Gilchrist County from a segment of
Alachua County. Florida's counties are subdivisions of the state government. In 1968, counties gained the power to develop their own charters. All but two of
Florida's county seats are incorporated municipalities. The exceptions are Crawfordville, county seat of rural Wakulla County, and East Naples, located outside
Naples city limits in Collier County.
</item 3>

<item 4>
Chris Meffert
Born in Ocala, Florida, Meffert graduated from Ocala High School. He then received his bachelor's degree from Florida State University and his law degree from
the Florida State University College of Law. He served as an assistant attorney general of Florida and then practiced law. In 1977, Meffert served as Mayor of
Ocala, Florida and was a Democrat. From 1980 to 1988, he served in the Florida House of Representatives. Meffert worked as a lobbyist and then was appointed
executive director of the Florida State Boxing Commission. Meffert died in Salt Springs, Florida in 2014. He had recently been diagnosed with amyotrophic
lateral sclerosis (ALS).
</item 4>

<item 5>
Vero Beach South, Florida
Vero Beach South is a census-designated place (CDP) in Indian River County, Florida, United States. The population was 23,092 at the 2010 census. It is part of
the Sebastian–Vero Beach Metropolitan Statistical Area.
</item 5>

<item 6>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 6>

<item 7>
East Palatka, Florida
East Palatka is a census-designated place (CDP) in Putnam County, Florida, United States. The population was 1,654 at the 2010 census.
</item 7>

<item 8>
Hillsborough River State Park
Hillsborough River State Park is located in the northeast corner of Hillsborough County, Florida near Zephyrhills (which is itself in Pasco County). It is a
popular park due to its proximity to the city of Tampa.
</item 8>

<item 9>
Pinellas County, Florida
Pinellas County is a county located in the state of Florida. As of the 2010 census, the population was 916,542. The county is part of the Tampa -- St.
Petersburg -- Clearwater, Florida Metropolitan Statistical Area. Clearwater is the county seat, and St. Petersburg is the largest city.
</item 9>

<item 10>
Holly Hill, Florida
Holly Hill is a city in Volusia County, Florida, United States. The population was 11,659 at the 2010 census. Holly Hill's city limits lie entirely on the
Florida mainland, unlike the larger cities on either side of it, Daytona Beach and Ormond Beach, which encompass both the mainland and the barrier island (beach
front) across the Halifax River.
</item 10>

<item 11>
Junior Stanislas
He started his career in the youth team of West Ham United at the age of 10 in 2000. He signed a three-year academy contract in the summer of 2006, playing
regularly for the under-18 side and reserves. In November 2008, he joined League One club Southend United on a six-week loan. He made his first-team debut for
West Ham in March 2009, at the age of 19. He signed a three-and-a-half-year contract in April 2009.
</item 11>

<item 12>
Econlockhatchee River
The Econlockhatchee River (Econ River for short) is an north-flowing blackwater tributary of the St. Johns River, the longest river in the U.S. state of
Florida. The Econ River flows through Osceola, Orange, and Seminole counties in Central Florida, just east of the Orlando Metropolitan Area (east of State Road
417). It is a designated Outstanding Florida Waters.
</item 12>

<item 13>
Tamiami, Florida
Tamiami is a census-designated place (CDP) in Miami-Dade County, Florida, United States. The population was 55,271 at the 2010 census.
</item 13>

<item 14>
Newport News, Virginia
Newport News is included in the Hampton Roads metropolitan area. It is at the southeastern end of the Virginia Peninsula, on the northern shore of the James
River extending southeast from Skiffe's Creek along many miles of waterfront to the river's mouth at Newport News Point on the harbor of Hampton Roads. The area
now known as Newport News was once a part of Warwick County. Warwick County was one of the eight original shires of Virginia, formed by the House of Burgesses
in the British Colony of Virginia by order of King Charles I in 1634. The county was largely composed of farms and undeveloped land until almost 250 years
later.
</item 14>

<item 15>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 15>

<item 16>
Technical Education Center Osceola
The Technical Education Center Osceola (TECO) is an institution in unincorporated Osceola County, Florida, United States designed to train individuals for
entry-level employment and to improve current job skills for employed students. In August 1999 the "Professional And Technical High School (PATHS)" opened on
TECO’s Central Florida campus. PATHS allows high school students from all over the Osceola County School District to take advantage of TECO’s technical
programs.
</item 16>

<item 17>
Hampton Double Square Historic District
The Hampton Double Square Historic District is a historic district located in Hampton, Iowa, United States. It has been listed on the National Register of
Historic Places since 2003. At the time of its nomination it contained 43 resources, which included 28 contributing buildings, two contributing sites, 10
non-contributing buildings, one non-contributing site, one non-contributing structures, and on non-contributing object. The town of Hampton was laid out by H.P.
Allen, who was the county surveyor, in June 1856. The original plat was eight blocks by eight blocks in the shape of an “L”. Near the center of the “L” was the
two-block, or double, square. While many county seats in Iowa have a courthouse square, the double square is a rarity. Four double squares were platted in Iowa,
but only those in Hampton and Sidney survived their early period of development. Estherville's square was platted as a four-block square, but its development
created a double square instead. Hampton has the only symmetrical double square plan in the state. The double square exemplifies the two primary functions of a
public square, both commercial and public development.
</item 17>

<item 18>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 18>

<item 19>
Quincy, Florida
Quincy is a city in Gadsden County, Florida, United States. The population was 7,972 at the 2010 census, up from 6,982 at the 2000 census. It is the county seat
of Gadsden County. Quincy is part of the Tallahassee, Florida Metropolitan Statistical Area.
</item 19>

<item 20>
Jacksonville, Florida
Spain ceded Florida to the British in 1763 after the French and Indian War, and the British soon constructed the King's Road connecting St. Augustine to
Georgia. The road crossed the St. Johns River at a narrow point, which the Seminole called Wacca Pilatka and the British called the Cow Ford or Cowford; these
names ostensibly reflect the fact that cattle were brought across the river there. The British introduced the cultivation of sugar cane, indigo and fruits as
well the export of lumber. As a result, the northeastern Florida area prospered economically more than it had under the Spanish. Britain ceded control of the
territory back to Spain in 1783, after its defeat in the American Revolutionary War, and the settlement at the Cow Ford continued to grow. After Spain ceded the
Florida Territory to the United States in 1821, American settlers on the north side of the Cow Ford decided to plan a town, laying out the streets and plats.
They soon named the town Jacksonville, after Andrew Jackson. Led by Isaiah D. Hart, residents wrote a charter for a town government, which was approved by the
Florida Legislative Council on February 9, 1832.
</item 20>

<item 21>
Florida
Florida i/ˈflɒrɪdə/ (Spanish for "flowery land") is a state located in the southeastern region of the United States. The state is bordered to the west by the
Gulf of Mexico, to the north by Alabama and Georgia, to the east by the Atlantic Ocean, and to the south by the Straits of Florida and the sovereign state of
Cuba. Florida is the 22nd most extensive, the 3rd most populous, and the 8th most densely populated of the United States. Jacksonville is the most populous city
in Florida, and the largest city by area in the contiguous United States. The Miami metropolitan area is the eighth-largest metropolitan area in the United
States. Tallahassee is the state capital.
</item 21>

<item 22>
Lanark Village, Florida
Lanark Village is an unincorporated community in Franklin County, Florida, United States, located along U.S. 98 on St. James Island, on the Gulf of Mexico.
</item 22>

<item 23>
Hampton Falls, New Hampshire
Hampton Falls (formerly the Third Parish and Hampton falls) is a New England town in Rockingham County, New Hampshire, United States. The population was 2,236
at the 2010 census.
</item 23>

<item 24>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 24>

<item 25>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 25>

<item 26>
WSFN
WSFN (790 AM) is a sports radio station in Brunswick, Georgia. WSFN programming is simulcast on WFNS 1350 AM and W279BC 103.7 FM. Southern Media Interactive LLC
also owns WSEG at Savannah and WFNS at Blackshear.
</item 26>

<item 27>
Wade Hampton, South Carolina
Wade Hampton is a census-designated place (CDP) in Greenville County, South Carolina, United States. The population was 20,622 at the 2010 census. It is named
for American Civil War general and South Carolina governor Wade Hampton.
</item 27>

<item 28>
Carver Ranches, West Park, Florida
Carver Ranches was a census-designated place (CDP) in Broward County, Florida, United States. The population was 4,299 at the 2000 census.
</item 28>

<item 29>
Burnt Store Marina, Florida
Burnt Store Marina is a census-designated place (CDP) in Lee County, Florida, United States. The population was 1,271 at the 2000 census. It is part of the Cape
Coral-Fort Myers, Florida Metropolitan Statistical Area.
</item 29>

<item 30>
Old Sparky
It was the sole means of execution in Florida from 1924 until 2000, when the Florida State Legislature, under pressure from the U.S. Supreme Court, signed
lethal injection into law. Although no one has been executed in this manner since 1999, prisoners awaiting execution on Florida's death row may still be
electrocuted at their request. It is currently located in Florida State Prison on the outskirts of Starke. It was notorious for frequent malfunctions in the
1990s, namely in the cases of Jesse Tafero (executed May 4, 1990), Pedro Medina (executed March 25, 1997) and Allen Lee Davis (executed July 8, 1999).
Reportedly, six - inch flames shot out of Tafero's head and 12 - inch flames shot out of Medina's head, raising the question whether use of the electric chair
was cruel and unusual punishment. After the Medina execution, Florida Attorney General Bob Butterworth commented, ``People who wish to commit murder, they'd
better not do it in the state of Florida because we may have a problem with the electric chair. ''
</item 30>

<item 31>
Maynard Evans High School
Maynard Evans High School is a high school located in Orlando, Florida, United States, served by Orange County Public Schools. The school's name is often
shortened to "Evans High School" or "E-HIGH", and the mascot for the school are the Trojans.
</item 31>

<item 32>
Miami
Cuban immigrants in the 1960s brought the Cuban sandwich, medianoche, Cuban espresso, and croquetas, all of which have grown in popularity to all Miamians, and
have become symbols of the city's varied cuisine. Today, these are part of the local culture, and can be found throughout the city in window cafés, particularly
outside of supermarkets and restaurants. Restaurants such as Versailles restaurant in Little Havana is a landmark eatery of Miami. Located on the Atlantic
Ocean, and with a long history as a seaport, Miami is also known for its seafood, with many seafood restaurants located along the Miami River, and in and around
Biscayne Bay. Miami is also the home of restaurant chains such as Burger King, Tony Roma's and Benihana.
</item 32>

<item 33>
Hammersley Fork
Hammersley Fork (also known as Hammersley Fork Creek) is a tributary of Kettle Creek in Potter County and Clinton County, Pennsylvania, in the United States. It
is approximately long and flows through Warton Township in Potter County and Leidy Township in Clinton County. The watershed of the stream has an area of . The
main rock formation in the watershed is the Pottsville Formation. A number of bridges cross the stream.
</item 33>

<item 34>
Leonhard Seppala
Leonhard Seppala was born in the village of Skibotn in Storfjord municipality, Troms county, Norway. He was the oldest-born child of father Isak Isaksson
Seppälä (of Swedish descent) and Anne Henriksdatter (of Finnish Norwegian Kven descent). His father's family name is of Finnish origin. When Seppala was two
years old, his family moved within Troms county to nearby Skjervøy municipality on the island of Skjervøya. While in Skjervøy, his father worked as a blacksmith
and fisherman, building up a relatively large estate. Seppala initially followed in his father's footsteps as both a blacksmith and a fisherman. However, he
emigrated to Alaska during the Nome gold rush of the 1900s. His friend Jafet Lindeberg had returned from Alaska and convinced Seppala to come to work for his
mining company in Nome.
</item 34>

<item 35>
Ellen Hamlin
Ellen Vesta Emery Hamlin (September 14, 1835 – February 1, 1925) was the second wife of Vice President Hannibal Hamlin who served in the first term of the
administration of President Abraham Lincoln. They were married a year after the death of his first wife Sarah Jane Emery in 1855 who was also her half-sister.
She had two children with Hannibal Hamlin: Hannibal Emery, who later became the attorney general of Maine, and Frank. Hamlin also had four children from his
first marriage: George Hamlin, Charles Hamlin, Cyrus Hamlin, and Sarah Hamlin Batchelder.
</item 35>

<item 36>
Eastern Shores (North Miami Beach)
Eastern Shores is a neighborhood within the city of North Miami Beach in Miami-Dade County, Florida, United States. It is located about north of Miami, just
south of the city of Aventura.
</item 36>

<item 37>
Kissimmee Prairie Preserve State Park
Kissimmee Prairie Preserve State Park is a Florida state park, located approximately 25 miles north of Okeechobee, off US 441.
</item 37>

<item 38>
Homewood, South Carolina
Homewood is a small unincorporated community in Horry County, South Carolina, United States, just north of Conway in the northeastern part of the state.
Homewood is located at the junction of South Carolina Highway 319 and U.S. Highway 701. There is an elementary school in the community. Many of the inhabitants
make a living from family farms, growing tobacco, corn, soybeans, and tomatoes.
</item 38>

<item 39>
Sean Hampton
Born in Ocala, Florida, Hampton is the youngest of five children of a dentist father and a professional model mother. After graduating high school, Hampton
enrolled at Stetson University to pursue a career in law. While in school he not only joined Sigma Nu fraternity (Delta Mu chapter), but caught onto acting.
After college he married his current wife Jennifer and the two moved to Los Angeles where they currently reside.
</item 39>

<item 40>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 40>

<item 41>
Tallahassee, Florida
Tallahassee / ˌtæləˈhæsi / is the capital of the U.S. state of Florida. It is the county seat and only incorporated municipality in Leon County. Tallahassee
became the capital of Florida, then the Florida Territory, in 1824. In 2016, the population was 190,894, making it the 7th - largest city in the U.S state of
Florida, and the 126th - largest city in the United States. The population of the Tallahassee metropolitan area was 379,627 as of 2016. Tallahassee is the
largest city in the Florida Panhandle region, and the main center for trade and agriculture in the Florida Big Bend and Southwest Georgia regions.
</item 41>

<item 42>
Hammertown, Ontario
Hammertown is a community located in the township of King, in Ontario, Canada, near the intersection of the 12th concession and 17th sideroad. It was once a
small hamlet which had a general store, blacksmith shop, a schoolhouse, and a post office. People who live in Hammertown provision most of their goods and
services from Nobleton, Bolton or Schomberg.
</item 42>

<item 43>
Jasmine Estates, Florida
Jasmine Estates is a census-designated place (CDP) in Pasco County, Florida, United States. The population was 18,989 at the 2010 census.
</item 43>

<item 44>
Solana, Florida
Solana is an unincorporated community and census-designated place (CDP) in Charlotte County, Florida, United States. The population was 742 at the 2010 census.
It is part of the Punta Gorda, Florida Metropolitan Statistical Area.
</item 44>

<item 45>
Villas, Florida
Villas is a census designated place (CDP) in Lee County, Florida, United States. The population was 11,346 at the 2000 census. It is part of the Cape Coral-Fort
Myers, Florida Metropolitan Statistical Area.
</item 45>

<item 46>
Shawn Swords
Jeffrey Shawn Swords (born December 27, 1973 in Ottawa, Ontario) is a Canadian basketball player. He played for Canada at the 2000 Summer Olympics.
</item 46>

<item 47>
Wright, Florida
Wright is a census-designated place (CDP) in Okaloosa County, Florida, United States. The population was 23,127 at the 2010 United States Census. It is part of
the Fort Walton Beach–Crestview–Destin Metropolitan Statistical Area.
</item 47>

<item 48>
Little Lake City, Florida
Little Lake City is an unincorporated community in Gilchrist County, Florida, United States. It is located on the Suwannee River, approximately northwest of
Bell.
</item 48>

<item 49>
Alafaya, Florida
Alafaya is a census-designated place and unincorporated area in Orange County, Florida, United States. The population was 78,113 at the 2010 census. It is part
of the Orlando–Kissimmee–Sanford, Florida Metropolitan Statistical Area. It is most known for the Waterford Lakes Town Center, a commercial outlet with various
shops.
</item 49>

<item 50>
Battle of Olustee
The Battle of Olustee or Battle of Ocean Pond was fought in Baker County, Florida on February 20, 1864, during the American Civil War. It was the only major
battle fought in Florida during the war.
</item 50>
=== END ITEM id=f29711bb480a664b ===

=== ITEM id=3b76ae70d707fd31 ===
Gold sentences and facts:
Sentence 0: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 0.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 0.1: Toyota and Nissan (then known as Datsun) introduced larger cars.
  Fact 0.2: The larger cars included the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and the Datsun 810.
  Fact 0.3: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 0.4: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 0.5: A decade after the 1973 oil crisis, Honda, Toyota and Nissan opened US assembly plants.
  Fact 0.6: Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 0.7: Honda, Toyota and Nissan established luxury divisions Acura, Lexus and Infiniti, respectively.
  Fact 0.8: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands.
Sentence 1: The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the North American version of the KA9 series Honda Legend.
  Fact 1.0: The Acura Legend is a mid-size luxury/executive car manufactured by Honda.
  Fact 1.1: The Acura Legend was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura.
  Fact 1.2: The Acura Legend was sold from 1985 to 1995.
  Fact 1.3: The Acura Legend was sold as a sedan, which was classified as a full-size car.
  Fact 1.4: The Acura Legend was sold as a coupe, which was classified as a mid-size car.
  Fact 1.5: The coupe's classification was similar to how the Honda Accord is set up today.
  Fact 1.6: The Acura Legend was the first flagship sedan sold under the Acura nameplate.
  Fact 1.7: The flagship sedan was renamed in 1996 as the Acura 3.5RL.
  Fact 1.8: The Acura 3.5RL was the North American version of the KA9 series Honda Legend.
Sentence 2: The Toyopet Master range also included the Masterline RR16 pickup, the Masterline RR17 van and the Masterline RR19 double pickup (with two rows of seats). They were introduced in November 1955, originally only as a single-cab pickup and a van. The double pickup was added in August 1956, around which time the engine was upgraded to provide . These replaced the SG commercial models and were the first car-based trucks to enter production in Japan. The Masterline commercial models were carried over after the discontinuation of the Master. They were built until replaced by a new Crown-based Masterline in March 1959, for the Toyota Store sales channel. A smaller Coronaline version was also developed to be sold through Toyopet dealers.
  Fact 2.0: The Toyopet Master range also included the Masterline RR16 pickup.
  Fact 2.1: The Toyopet Master range also included the Masterline RR17 van.
  Fact 2.2: The Toyopet Master range also included the Masterline RR19 double pickup, which had two rows of seats.
  Fact 2.3: The Masterline RR16 pickup, RR17 van and RR19 double pickup were introduced in November 1955.
  Fact 2.4: The Masterline models were introduced originally only as a single-cab pickup and a van.
  Fact 2.5: The double pickup was added in August 1956.
  Fact 2.6: Around the time the double pickup was added, the engine was upgraded.
  Fact 2.7: The Masterline models replaced the SG commercial models.
  Fact 2.8: The Masterline models were the first car-based trucks to enter production in Japan.
  Fact 2.9: The Masterline commercial models were carried over after the discontinuation of the Master.
  Fact 2.10: The Masterline commercial models were built until they were replaced by a new Crown-based Masterline in March 1959.
  Fact 2.11: The new Crown-based Masterline was for the Toyota Store sales channel.
  Fact 2.12: A smaller Coronaline version was also developed.
  Fact 2.13: The Coronaline was to be sold through Toyopet dealers.

Retrieved items:
<item 1>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 1>

<item 2>
Acura EL
The Acura EL is a subcompact executive car that was built at Honda's Alliston, Ontario, plant, and also the first Acura built in Canada. The EL is a
badge-engineered Honda Civic with a higher level of features.
</item 2>

<item 3>
Toyopet Master
The Toyopet Master range also included the Masterline RR16 pickup, the Masterline RR17 van and the Masterline RR19 double pickup (with two rows of seats). They
were introduced in November 1955, originally only as a single-cab pickup and a van. The double pickup was added in August 1956, around which time the engine was
upgraded to provide . These replaced the SG commercial models and were the first car-based trucks to enter production in Japan. The Masterline commercial models
were carried over after the discontinuation of the Master. They were built until replaced by a new Crown-based Masterline in March 1959, for the Toyota Store
sales channel. A smaller Coronaline version was also developed to be sold through Toyopet dealers.
</item 3>

<item 4>
Acura Legend
The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand,
Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the
Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the
North American version of the KA9 series Honda Legend.
</item 4>

<item 5>
Toyota Automobile Museum
The is a large museum showcasing Toyota's storied past. It is a large complex located in Nagakute city, a city close to Nagoya, Japan.
</item 5>

<item 6>
Automotive industry
Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5
Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France
3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China
1,715,871
</item 6>

<item 7>
Toyota
From September 1947, Toyota's small - sized vehicles were sold under the name ``Toyopet ''(トヨペット). The first vehicle sold under this name was the Toyopet SA,
but it also included vehicles such as the Toyopet SB light truck, Toyopet Stout light truck, Toyopet Crown, Toyopet Master, and the Toyopet Corona. The word``
Toyopet (Japanese article)'' was a nickname given to the Toyota SA due to its small size, as the result of a naming contest the Toyota Company organized in
1947. However, when Toyota eventually entered the American market in 1957 with the Crown, the name was not well received due to connotations of toys and pets.
The name was soon dropped for the American market, but continued in other markets until the mid-1960s.
</item 7>

<item 8>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 8>

<item 9>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 9>

<item 10>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 10>
=== END ITEM id=3b76ae70d707fd31 ===
