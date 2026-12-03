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

This file has 2 items.

=== ITEM id=9af819d5b5e605a7 ===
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
Chris Meffert
Born in Ocala, Florida, Meffert graduated from Ocala High School. He then received his bachelor's degree from Florida State University and his law degree from
the Florida State University College of Law. He served as an assistant attorney general of Florida and then practiced law. In 1977, Meffert served as Mayor of
Ocala, Florida and was a Democrat. From 1980 to 1988, he served in the Florida House of Representatives. Meffert worked as a lobbyist and then was appointed
executive director of the Florida State Boxing Commission. Meffert died in Salt Springs, Florida in 2014. He had recently been diagnosed with amyotrophic
lateral sclerosis (ALS).
</item 1>

<item 2>
Jacksonville, Florida
Spain ceded Florida to the British in 1763 after the French and Indian War, and the British soon constructed the King's Road connecting St. Augustine to
Georgia. The road crossed the St. Johns River at a narrow point, which the Seminole called Wacca Pilatka and the British called the Cow Ford or Cowford; these
names ostensibly reflect the fact that cattle were brought across the river there. The British introduced the cultivation of sugar cane, indigo and fruits as
well the export of lumber. As a result, the northeastern Florida area prospered economically more than it had under the Spanish. Britain ceded control of the
territory back to Spain in 1783, after its defeat in the American Revolutionary War, and the settlement at the Cow Ford continued to grow. After Spain ceded the
Florida Territory to the United States in 1821, American settlers on the north side of the Cow Ford decided to plan a town, laying out the streets and plats.
They soon named the town Jacksonville, after Andrew Jackson. Led by Isaiah D. Hart, residents wrote a charter for a town government, which was approved by the
Florida Legislative Council on February 9, 1832.
</item 2>

<item 3>
Solana, Florida
Solana is an unincorporated community and census-designated place (CDP) in Charlotte County, Florida, United States. The population was 742 at the 2010 census.
It is part of the Punta Gorda, Florida Metropolitan Statistical Area.
</item 3>

<item 4>
Ocala, Florida
Ocala (/ oʊ ˈkælə / oh - KAL - ə) is a city located in Northern Florida. As of the 2013 census, its population, estimated by the United States Census Bureau,
was 57,468, making it the 45th most populated city in Florida.
</item 4>

<item 5>
Sam A. LeBlanc III
Samuel Albert LeBlanc, III (born November 12, 1938), is a lawyer from St. Francisville in West Feliciana Parish, Louisiana, who is a Democratic former member of
the Louisiana House of Representatives for District 86 in Jefferson and Orleans parishes. His legislative tenure from 1972 to 1980 corresponded with the first
two terms of Governor Edwin Edwards.
</item 5>

<item 6>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 6>

<item 7>
Air Force Armament Museum
The Air Force Armament Museum, adjacent to Eglin Air Force Base, Florida, is the only facility in the U.S. dedicated to the display of Air Force armament.
Founded in 1975, it was originally located in a converted gymnasium on the northeastern edge of the Eglin main base, adjacent to Valparaiso, Florida.
</item 7>

<item 8>
Lanark Village, Florida
Lanark Village is an unincorporated community in Franklin County, Florida, United States, located along U.S. 98 on St. James Island, on the Gulf of Mexico.
</item 8>

<item 9>
Eastern Shores (North Miami Beach)
Eastern Shores is a neighborhood within the city of North Miami Beach in Miami-Dade County, Florida, United States. It is located about north of Miami, just
south of the city of Aventura.
</item 9>

<item 10>
WMOP
WMOP is a commercial radio station in Ocala, Florida, broadcasting to the Gainesville-Ocala, Florida area on 900 AM. WMOP is the FOX Sports Radio affiliate for
Ocala; additionally, it produces local content which is also broadcast on Gainesville station WGGG, owned by the same company and co-marketed together with WMOP
as "Florida Sports Talk Radio". WMOP originally signed on in 1953. The current sports format began in 1996.
</item 10>

<item 11>
WSFN
WSFN (790 AM) is a sports radio station in Brunswick, Georgia. WSFN programming is simulcast on WFNS 1350 AM and W279BC 103.7 FM. Southern Media Interactive LLC
also owns WSEG at Savannah and WFNS at Blackshear.
</item 11>

<item 12>
South Portsmouth, Kentucky
South Portsmouth is an unincorporated community in Greenup County, Kentucky, United States. South Portsmouth is located on the Ohio River across from
Portsmouth, Ohio and west of South Shore, Kentucky. Kentucky Route 8 passes through the community.
</item 12>

<item 13>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 13>

<item 14>
John Anderson Lodge
The John Anderson Lodge is an historic site in Ormond Beach, Florida, United States, built for Ormond Beach promoter John Anderson (1853–1911). It is located at
71 Orchard Lane. On September 6, 1989, it was added to the U.S. National Register of Historic Places.
</item 14>

<item 15>
Wright, Florida
Wright is a census-designated place (CDP) in Okaloosa County, Florida, United States. The population was 23,127 at the 2010 United States Census. It is part of
the Fort Walton Beach–Crestview–Destin Metropolitan Statistical Area.
</item 15>

<item 16>
Kevin P. Murphy
Kevin P. Murphy (born 1965) is a former Democratic member of the Pennsylvania House of Representatives. As a freshman legislator, he regularly worked at his
district office's unique drive-through window designed to speed constituent service.
</item 16>

<item 17>
Shawn Swords
Jeffrey Shawn Swords (born December 27, 1973 in Ottawa, Ontario) is a Canadian basketball player. He played for Canada at the 2000 Summer Olympics.
</item 17>

<item 18>
WaterColor, Florida
WaterColor is an unincorporated master-planned community located in Seagrove Beach on the Northwest Gulf Coast of Florida, United States near Destin. This
Southern resort and residential community was planned by Cooper, Robertson & Partners, under the direction of The St. Joe Company. The St. Joe Company has owned
the land since 1927. WaterColor is located in Walton County.
</item 18>

<item 19>
Second Seminole War
The Second Seminole War, also known as the Florida War, was a conflict from 1835 to 1842 in Florida between various groups of Native Americans collectively
known as Seminoles and the United States, part of a series of conflicts called the Seminole Wars. The Second Seminole War, often referred to as the Seminole
War, is regarded as ``the longest and most costly of the Indian conflicts of the United States. ''
</item 19>

<item 20>
Princeton, Florida
Princeton is a census-designated place (CDP) and unincorporated community in Miami-Dade County, Florida, United States. The population was 22,038 at the 2010
census.
</item 20>

<item 21>
Hank Moonjean
Hank Moonjean died from pancreatic cancer at his Hollywood Hills residence on October 7, 2012, at the age of 82. He was survived by his partner of 53 years,
Bradley Bennett.
</item 21>

<item 22>
West DeLand, Florida
West DeLand is a census-designated place (CDP) in Volusia County, Florida, United States. The population was 3,535 at the 2010 census.
</item 22>

<item 23>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 23>

<item 24>
WKTK
WKTK is a commercial radio station licensed in Crystal River, Florida, broadcasting to the Gainesville–Ocala, Florida area on 98.5 FM.
</item 24>

<item 25>
Bee Ridge Woman's Club
The Bee Ridge Woman's Club is a historic woman's club in Sarasota, Florida, United States. The club was founded in 1915 as the Get-Together-Club and took its
name as Bee Ridge Woman's club in 1917. In 1922 construction began on a clubhouse and the building was completed in 1923. It is located at 4919 Andrew Avenue.
On February 10, 1995, it was added to the U.S. National Register of Historic Places.
</item 25>

<item 26>
Alain Gustave
Alain Gustave (born October 5, 1986) is a Haitian soccer player who currently plays for Sevilla FC Puerto Rico of the Puerto Rico Soccer League. He also plays
for the Haiti national football team.
</item 26>

<item 27>
Jeremy Staat
Jeremy Ray Staat (born October 10, 1976) is a former American football defensive end who played for the Pittsburgh Steelers from 1998 and the St. Louis Rams for
two games in 2003. He also played for the Los Angeles Avengers arena football team. He is a United States Marine, and has served in Iraq.
</item 27>

<item 28>
Naples, Florida
Naples is a city in Collier County, Florida, United States. As of 2015, the city's population was about 20,600. Naples is a principal city of the Naples - Marco
Island, Florida Metropolitan Statistical Area, which had a population of about 322,000 as of 2015. Naples is one of the wealthiest cities in the United States,
with the sixth highest per capita income in the country, and the second highest proportion of millionaires per capita in the US. Real estate is among the most
expensive in the country, with houses for sale in excess of $40 million.
</item 28>

<item 29>
Leo Harris
Leo A. Harris (August 6, 1904 – April 22, 1990) was an American athlete, coach, and athletic director. He played college football at Stanford University,
coached football and basketball at Fresno State College, and was the first athletic director for the University of Oregon, bringing success to a financially
troubled system. He was also known for his handshake deal with Walt Disney that permitted the University of Oregon to use the likeness of Donald Duck as the
basis for its mascot, the Oregon Duck.
</item 29>

<item 30>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 30>

<item 31>
Econlockhatchee River
The Econlockhatchee River (Econ River for short) is an north-flowing blackwater tributary of the St. Johns River, the longest river in the U.S. state of
Florida. The Econ River flows through Osceola, Orange, and Seminole counties in Central Florida, just east of the Orlando Metropolitan Area (east of State Road
417). It is a designated Outstanding Florida Waters.
</item 31>

<item 32>
Newport News, Virginia
Newport News is included in the Hampton Roads metropolitan area. It is at the southeastern end of the Virginia Peninsula, on the northern shore of the James
River extending southeast from Skiffe's Creek along many miles of waterfront to the river's mouth at Newport News Point on the harbor of Hampton Roads. The area
now known as Newport News was once a part of Warwick County. Warwick County was one of the eight original shires of Virginia, formed by the House of Burgesses
in the British Colony of Virginia by order of King Charles I in 1634. The county was largely composed of farms and undeveloped land until almost 250 years
later.
</item 32>

<item 33>
East Palatka, Florida
East Palatka is a census-designated place (CDP) in Putnam County, Florida, United States. The population was 1,654 at the 2010 census.
</item 33>

<item 34>
The Rehabilitation Center at Hollywood Hills
The Rehabilitation Center at Hollywood Hills was a private nursing home located in Hollywood, Florida, United States with 152 beds. It was owned by Jack Michel
and affiliated with Larkin Community Hospital. It was acquired by Hollywood Property Investments in 2015.
</item 34>

<item 35>
Hillsborough River State Park
Hillsborough River State Park is located in the northeast corner of Hillsborough County, Florida near Zephyrhills (which is itself in Pasco County). It is a
popular park due to its proximity to the city of Tampa.
</item 35>

<item 36>
Hammertown, Ontario
Hammertown is a community located in the township of King, in Ontario, Canada, near the intersection of the 12th concession and 17th sideroad. It was once a
small hamlet which had a general store, blacksmith shop, a schoolhouse, and a post office. People who live in Hammertown provision most of their goods and
services from Nobleton, Bolton or Schomberg.
</item 36>

<item 37>
Miami
Cuban immigrants in the 1960s brought the Cuban sandwich, medianoche, Cuban espresso, and croquetas, all of which have grown in popularity to all Miamians, and
have become symbols of the city's varied cuisine. Today, these are part of the local culture, and can be found throughout the city in window cafés, particularly
outside of supermarkets and restaurants. Restaurants such as Versailles restaurant in Little Havana is a landmark eatery of Miami. Located on the Atlantic
Ocean, and with a long history as a seaport, Miami is also known for its seafood, with many seafood restaurants located along the Miami River, and in and around
Biscayne Bay. Miami is also the home of restaurant chains such as Burger King, Tony Roma's and Benihana.
</item 37>

<item 38>
Homewood, South Carolina
Homewood is a small unincorporated community in Horry County, South Carolina, United States, just north of Conway in the northeastern part of the state.
Homewood is located at the junction of South Carolina Highway 319 and U.S. Highway 701. There is an elementary school in the community. Many of the inhabitants
make a living from family farms, growing tobacco, corn, soybeans, and tomatoes.
</item 38>

<item 39>
Ellen Hamlin
Ellen Vesta Emery Hamlin (September 14, 1835 – February 1, 1925) was the second wife of Vice President Hannibal Hamlin who served in the first term of the
administration of President Abraham Lincoln. They were married a year after the death of his first wife Sarah Jane Emery in 1855 who was also her half-sister.
She had two children with Hannibal Hamlin: Hannibal Emery, who later became the attorney general of Maine, and Frank. Hamlin also had four children from his
first marriage: George Hamlin, Charles Hamlin, Cyrus Hamlin, and Sarah Hamlin Batchelder.
</item 39>

<item 40>
Glenn Chadbourne
Glenn Chadbourne attended Lincoln Academy before continuing his education at The Portland School of Art. He also attended the University of Maine at Augusta, as
well as the University of Southern Maine.
</item 40>

<item 41>
Hammersley Fork
Hammersley Fork (also known as Hammersley Fork Creek) is a tributary of Kettle Creek in Potter County and Clinton County, Pennsylvania, in the United States. It
is approximately long and flows through Warton Township in Potter County and Leidy Township in Clinton County. The watershed of the stream has an area of . The
main rock formation in the watershed is the Pottsville Formation. A number of bridges cross the stream.
</item 41>

<item 42>
Alafaya, Florida
Alafaya is a census-designated place and unincorporated area in Orange County, Florida, United States. The population was 78,113 at the 2010 census. It is part
of the Orlando–Kissimmee–Sanford, Florida Metropolitan Statistical Area. It is most known for the Waterford Lakes Town Center, a commercial outlet with various
shops.
</item 42>

<item 43>
Tom Flannery
Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of
the most gifted songwriters to emerge at the turn of the century."
</item 43>

<item 44>
List of counties in Florida
There are 67 counties in the state of Florida. It became a territory of the U.S. in 1821 with two counties complementing the provincial divisions retained as a
Spanish territory: Escambia to the west and St. Johns to the east, divided by the Suwannee River. All of the other counties were apportioned from these two
original counties. Florida became the 27th U.S. state in 1845, and its last county was created in 1925 with the formation of Gilchrist County from a segment of
Alachua County. Florida's counties are subdivisions of the state government. In 1968, counties gained the power to develop their own charters. All but two of
Florida's county seats are incorporated municipalities. The exceptions are Crawfordville, county seat of rural Wakulla County, and East Naples, located outside
Naples city limits in Collier County.
</item 44>

<item 45>
Broward Correctional Institution
The Broward Correctional Institution (BCI) was a correctional facility located in the former Country Estates CDP and in Southwest Ranches, Florida, operated by
the Florida Department of Corrections. The Region IV Correctional Facility Office is located on the grounds of Broward Correctional Institution in the former
Country Estates CDP. The prison was in proximity to Pembroke Pines. It was located along Sheridan Street, near U.S. Route 27.
</item 45>

<item 46>
John and Elizabeth Shaw Sundy House
The John and Elizabeth Shaw Sundy House is a historic home in Delray Beach, Florida, United States. It is located at 106 South Swinton Avenue. On January 16,
1992, it was added to the U.S. National Register of Historic Places.
</item 46>

<item 47>
Carver Ranches, West Park, Florida
Carver Ranches was a census-designated place (CDP) in Broward County, Florida, United States. The population was 4,299 at the 2000 census.
</item 47>

<item 48>
Holly Hill, Florida
Holly Hill is a city in Volusia County, Florida, United States. The population was 11,659 at the 2010 census. Holly Hill's city limits lie entirely on the
Florida mainland, unlike the larger cities on either side of it, Daytona Beach and Ormond Beach, which encompass both the mainland and the barrier island (beach
front) across the Halifax River.
</item 48>

<item 49>
Vero Beach South, Florida
Vero Beach South is a census-designated place (CDP) in Indian River County, Florida, United States. The population was 23,092 at the 2010 census. It is part of
the Sebastian–Vero Beach Metropolitan Statistical Area.
</item 49>

<item 50>
Sam Small
Samuel John Small (15 May 1912 – 19 December 1993) was an English footballer who played as a centre-forward in the Football League for Birmingham, West Ham
United and Brighton & Hove Albion.
</item 50>

<item 51>
Batson, Texas
Batson is an unincorporated community located on State Highway 105 in southwestern Hardin County, Texas, United States. It is part of the Beaumont–Port Arthur
Metropolitan Statistical Area.
</item 51>

<item 52>
Tamiami, Florida
Tamiami is a census-designated place (CDP) in Miami-Dade County, Florida, United States. The population was 55,271 at the 2010 census.
</item 52>

<item 53>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 53>

<item 54>
University of Miami
University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years
ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost
Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S.
Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis
Website www.miami.edu
</item 54>

<item 55>
Jasmine Estates, Florida
Jasmine Estates is a census-designated place (CDP) in Pasco County, Florida, United States. The population was 18,989 at the 2010 census.
</item 55>

<item 56>
Snettisham, Juneau
Snettisham is a locale and former populated place in the City and Borough of Juneau, Alaska, United States. Based on the mainland coast of Stephens Passage, it
is southeast of the city of Juneau. The area was named by George Vancouver in 1794; the bay on which Snettisham was located (Port Snettisham) was named for the
town of Snettisham in England. It was established as a gold- and silver-mining camp around 1895, its operations being linked to those in the immediate Juneau
area, and it remained a small harbor village until 1926. The United States Department of the Treasury designated Snettisham as one of several of Alaska's
"special" landing places for vessels carrying "coal, salt, railroad iron, and other like items in bulk". The designation was meant to encourage the construction
of facilities to accommodate these shipments, thus stimulating creation and growth of local businesses.
</item 56>

<item 57>
Charleston, South Carolina
During this period, the Weapons Station was the Atlantic Fleet's loadout base for all nuclear ballistic missile submarines. Two SSBN "Boomer" squadrons and a
submarine tender were homeported at the Weapons Station, while one SSN attack squadron, Submarine Squadron 4, and a submarine tender were homeported at the
Naval Base. At the 1996 closure of the station's Polaris Missile Facility Atlantic (POMFLANT), over 2,500 nuclear warheads and their UGM-27 Polaris, UGM-73
Poseidon, and UGM-96 Trident I delivery missiles (SLBM) were stored and maintained, guarded by a U.S. Marine Corps security force company.
</item 57>

<item 58>
Pinellas County, Florida
Pinellas County is a county located in the state of Florida. As of the 2010 census, the population was 916,542. The county is part of the Tampa -- St.
Petersburg -- Clearwater, Florida Metropolitan Statistical Area. Clearwater is the county seat, and St. Petersburg is the largest city.
</item 58>

<item 59>
Hampton Falls, New Hampshire
Hampton Falls (formerly the Third Parish and Hampton falls) is a New England town in Rockingham County, New Hampshire, United States. The population was 2,236
at the 2010 census.
</item 59>

<item 60>
Kevin Slowey
Kevin Michael Slowey (born May 4, 1984) is an American former professional baseball pitcher. Slowey was selected by the Minnesota Twins with the 73rd pick in
the second round of the 2005 Major League Baseball Draft. He also played for the Miami Marlins. After his playing career ended he joined the Major League
Baseball Players Association as an assistant.
</item 60>

<item 61>
Seama, New Mexico
Seama is a census-designated place (CDP) in Cibola County, New Mexico, United States. The population was 465 at the 2010 census.
</item 61>

<item 62>
WUSH
WUSH is a country music formatted broadcast radio station licensed to Poquoson, Virginia, serving Hampton Roads. WUSH is owned and operated by Sinclair
Telecable, Inc.
</item 62>

<item 63>
Battle of Olustee
The Battle of Olustee or Battle of Ocean Pond was fought in Baker County, Florida on February 20, 1864, during the American Civil War. It was the only major
battle fought in Florida during the war.
</item 63>

<item 64>
Frank Campos
Born in Havana, Campos played in organized baseball for nine seasons (1944–1945; 1948–1954). He made his debut with Washington after winning the 1951 batting
championship of the Class B Tri-State League, batting .368 with 177 hits. In his debut game for the Senators on September 11, 1951, Campos doubled in his first
MLB at bat off Howie Judson of the Chicago White Sox. He continued his hot streak by racking up four multi-hit games in his next seven Major League appearances,
and batted .423 with 11 hits in 26 at bats during his September trial.
</item 64>

<item 65>
Wade Hampton, South Carolina
Wade Hampton is a census-designated place (CDP) in Greenville County, South Carolina, United States. The population was 20,622 at the 2010 census. It is named
for American Civil War general and South Carolina governor Wade Hampton.
</item 65>

<item 66>
Burnt Store Marina, Florida
Burnt Store Marina is a census-designated place (CDP) in Lee County, Florida, United States. The population was 1,271 at the 2000 census. It is part of the Cape
Coral-Fort Myers, Florida Metropolitan Statistical Area.
</item 66>

<item 67>
Douglas Fairbairn
Born Douglas Behl in Elmira, New York, to Jean Melissa "Missy" (née Fairbairn) and Martin E. Behl. His father was born in Westphalen, Germany, and came to
America as a toddler. His mother was born in Huntsville, Ontario, Canada. His parents moved around a lot, married in Cleveland, Ohio in 1918, they lived in
Pennsylvania, New York, and New Jersey. His parents got a divorce when he was a child and he never saw his father again. (His father moved back to New York City
and later died in Santa Barbara, California in 1967.) His mother later remarried, to Wesley Hibbard Bunce, and they moved to Coconut Grove, Florida in 1938.
After going by Douglas Bunce for a time, although not officially, he legally changed his last name to his mother's maiden name in 1955.
</item 67>

<item 68>
Kendall Green, Pompano Beach, Florida
Kendall Green was a census-designated place (CDP) in Broward County, Florida, United States, and is now a neighborhood of Pompano Beach, Florida. The population
was 3,084 at the 2000 census.
</item 68>

<item 69>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 69>

<item 70>
Tallahassee, Florida
Tallahassee / ˌtæləˈhæsi / is the capital of the U.S. state of Florida. It is the county seat and only incorporated municipality in Leon County. Tallahassee
became the capital of Florida, then the Florida Territory, in 1824. In 2016, the population was 190,894, making it the 7th - largest city in the U.S state of
Florida, and the 126th - largest city in the United States. The population of the Tallahassee metropolitan area was 379,627 as of 2016. Tallahassee is the
largest city in the Florida Panhandle region, and the main center for trade and agriculture in the Florida Big Bend and Southwest Georgia regions.
</item 70>

<item 71>
Technical Education Center Osceola
The Technical Education Center Osceola (TECO) is an institution in unincorporated Osceola County, Florida, United States designed to train individuals for
entry-level employment and to improve current job skills for employed students. In August 1999 the "Professional And Technical High School (PATHS)" opened on
TECO’s Central Florida campus. PATHS allows high school students from all over the Osceola County School District to take advantage of TECO’s technical
programs.
</item 71>

<item 72>
Smith Island, Maryland
Smith Island is an island on the Chesapeake Bay, on the border of Maryland and Virginia territorial waters in the United States.
</item 72>

<item 73>
Indian River Charter High School
Founded in 1998, Indian River Charter High School enrolls 750 students in grades 9 through 12. Located next door to Indian River State College’s Mueller Campus,
students are encouraged to participate in dual enrollment. IRCHS has regularly rated an “A” or “B” school by Florida’s School Rating System and has been the
highest rated high school in Indian River County for the past ten years. Students shoulder a great deal of responsibility within the school environment, from
the open campus, to Homebase expectations, and participation in community projects such as cultural events, government meetings, and volunteer activities. Each
student is expected to follow a seven point behavior contract in order to remain a student at IRCHS. All students, staff and board members are required to
submit to random drug testing in order to remain in the school.
</item 73>

<item 74>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 74>

<item 75>
Hayneville, Alabama
Hayneville is a town in Lowndes County, Alabama, United States. At the 2010 census the population was 932, down from its record high of 1,177 in 2000. The city
is the county seat of Lowndes County. It is also part of the Montgomery Metropolitan Statistical Area. It initially incorporated in 1831, but lapsed, finally
reincorporating in 1967. Before 1970, the town appeared only twice on the U.S. Census: in 1850 and 1890. The 1850 estimate of 800 residents ranked it as the
largest town in the county at the time.
</item 75>

<item 76>
WGLF
WGLF (104.1 FM) is a classic hits radio station in the Tallahassee, Florida, market owned by Cumulus Licensing LLC. Its studios are located in the westside of
Tallahassee and its transmitter is based east of the city near Lloyd, Florida.
</item 76>

<item 77>
Hampton Bluffs
The Hampton Bluffs () are a group of three rock bluffs on the east side of Larsen Inlet, Graham Land, Antarctica. They were mapped from surveys by the Falkland
Islands Dependencies Survey (FIDS) (1960–61), and were named by the UK Antarctic Place-Names Committee for Ian F.G. Hampton, an FIDS physiologist at Hope Bay in
1959 and 1960.
</item 77>

<item 78>
Sean Hampton
Born in Ocala, Florida, Hampton is the youngest of five children of a dentist father and a professional model mother. After graduating high school, Hampton
enrolled at Stetson University to pursue a career in law. While in school he not only joined Sigma Nu fraternity (Delta Mu chapter), but caught onto acting.
After college he married his current wife Jennifer and the two moved to Los Angeles where they currently reside.
</item 78>

<item 79>
Florida
Florida i/ˈflɒrɪdə/ (Spanish for "flowery land") is a state located in the southeastern region of the United States. The state is bordered to the west by the
Gulf of Mexico, to the north by Alabama and Georgia, to the east by the Atlantic Ocean, and to the south by the Straits of Florida and the sovereign state of
Cuba. Florida is the 22nd most extensive, the 3rd most populous, and the 8th most densely populated of the United States. Jacksonville is the most populous city
in Florida, and the largest city by area in the contiguous United States. The Miami metropolitan area is the eighth-largest metropolitan area in the United
States. Tallahassee is the state capital.
</item 79>

<item 80>
Golden Lakes, Florida
Golden Lakes was a census-designated place (CDP) in Palm Beach County, Florida, United States. The population was 6,694 at the 2000 census.
</item 80>

<item 81>
Quincy, Florida
Quincy is a city in Gadsden County, Florida, United States. The population was 7,972 at the 2010 census, up from 6,982 at the 2000 census. It is the county seat
of Gadsden County. Quincy is part of the Tallahassee, Florida Metropolitan Statistical Area.
</item 81>

<item 82>
Kissimmee Prairie Preserve State Park
Kissimmee Prairie Preserve State Park is a Florida state park, located approximately 25 miles north of Okeechobee, off US 441.
</item 82>

<item 83>
Villas, Florida
Villas is a census designated place (CDP) in Lee County, Florida, United States. The population was 11,346 at the 2000 census. It is part of the Cape Coral-Fort
Myers, Florida Metropolitan Statistical Area.
</item 83>

<item 84>
J. P. Hayes
Hayes was born and raised in Appleton, Wisconsin. He attended the University of Texas at El Paso, where he was a member of the golf team. He majored in
marketing and graduated in 1988. In 1989, he turned professional.
</item 84>

<item 85>
Hamma Hammami
Hamma Hammami was born on 8 January 1952 in El Aroussa, Tunisia. He is married to the human rights lawyer Radhia Nasraoui. Together they have three daughters,
Nadia, Oussaïma and Sarah.
</item 85>

<item 86>
Old Sparky
It was the sole means of execution in Florida from 1924 until 2000, when the Florida State Legislature, under pressure from the U.S. Supreme Court, signed
lethal injection into law. Although no one has been executed in this manner since 1999, prisoners awaiting execution on Florida's death row may still be
electrocuted at their request. It is currently located in Florida State Prison on the outskirts of Starke. It was notorious for frequent malfunctions in the
1990s, namely in the cases of Jesse Tafero (executed May 4, 1990), Pedro Medina (executed March 25, 1997) and Allen Lee Davis (executed July 8, 1999).
Reportedly, six - inch flames shot out of Tafero's head and 12 - inch flames shot out of Medina's head, raising the question whether use of the electric chair
was cruel and unusual punishment. After the Medina execution, Florida Attorney General Bob Butterworth commented, ``People who wish to commit murder, they'd
better not do it in the state of Florida because we may have a problem with the electric chair. ''
</item 86>

<item 87>
Sunset Beach, Oregon
Sunset Beach is a small unincorporated community located between the cities of Seaside and Warrenton in Clatsop County, Oregon, United States. Sunset Beach is
located between U.S. Route 101, Neacoxie Lake and the Pacific Ocean. It serves as the northernmost access to the resort community of Surf Pines, and provides
motor vehicle beach access. The "Fort to Sea Trail", which follows the route used by the Lewis and Clark Expedition when hiking from Fort Clatsop to the Pacific
Ocean, ends at the beach access. A beach of the same name is west of the community.
</item 87>

<item 88>
Little Lake City, Florida
Little Lake City is an unincorporated community in Gilchrist County, Florida, United States. It is located on the Suwannee River, approximately northwest of
Bell.
</item 88>

<item 89>
Hampton Double Square Historic District
The Hampton Double Square Historic District is a historic district located in Hampton, Iowa, United States. It has been listed on the National Register of
Historic Places since 2003. At the time of its nomination it contained 43 resources, which included 28 contributing buildings, two contributing sites, 10
non-contributing buildings, one non-contributing site, one non-contributing structures, and on non-contributing object. The town of Hampton was laid out by H.P.
Allen, who was the county surveyor, in June 1856. The original plat was eight blocks by eight blocks in the shape of an “L”. Near the center of the “L” was the
two-block, or double, square. While many county seats in Iowa have a courthouse square, the double square is a rarity. Four double squares were platted in Iowa,
but only those in Hampton and Sidney survived their early period of development. Estherville's square was platted as a four-block square, but its development
created a double square instead. Hampton has the only symmetrical double square plan in the state. The double square exemplifies the two primary functions of a
public square, both commercial and public development.
</item 89>

<item 90>
Leonhard Seppala
Leonhard Seppala was born in the village of Skibotn in Storfjord municipality, Troms county, Norway. He was the oldest-born child of father Isak Isaksson
Seppälä (of Swedish descent) and Anne Henriksdatter (of Finnish Norwegian Kven descent). His father's family name is of Finnish origin. When Seppala was two
years old, his family moved within Troms county to nearby Skjervøy municipality on the island of Skjervøya. While in Skjervøy, his father worked as a blacksmith
and fisherman, building up a relatively large estate. Seppala initially followed in his father's footsteps as both a blacksmith and a fisherman. However, he
emigrated to Alaska during the Nome gold rush of the 1900s. His friend Jafet Lindeberg had returned from Alaska and convinced Seppala to come to work for his
mining company in Nome.
</item 90>

<item 91>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 91>

<item 92>
WGSX
WGSX (104.3 FM) is a radio station licensed to Lynn Haven, Florida, United States. The station serves the Panama City area. The station is owned by Horizon
Broadcasting Company, Inc.
</item 92>

<item 93>
Zephyrhills North, Florida
Zephyrhills North is a census-designated place (CDP) in Pasco County, Florida, United States. The population was 2,544 at the 2000 census.
</item 93>

<item 94>
Junior Stanislas
He started his career in the youth team of West Ham United at the age of 10 in 2000. He signed a three-year academy contract in the summer of 2006, playing
regularly for the under-18 side and reserves. In November 2008, he joined League One club Southend United on a six-week loan. He made his first-team debut for
West Ham in March 2009, at the age of 19. He signed a three-and-a-half-year contract in April 2009.
</item 94>

<item 95>
Dry Tortugas
The Dry Tortugas are a small group of islands, located in the Gulf of Mexico at the end of the Florida Keys, United States, about west of Key West, and west of
the Marquesas Keys, the closest islands. Still farther west is the Tortugas Bank, which is submerged. The first Europeans to discover the islands were the
Spanish in 1513, led by explorer Juan Ponce de León. The archipelago's name derives from the lack of fresh water springs, and the presence of turtles. They are
an unincorporated area of Monroe County, Florida, and belong to the Lower Keys Census County Division. With their surrounding waters, they constitute the Dry
Tortugas National Park.
</item 95>

<item 96>
Debbie Wasserman Schultz
Deborah Wasserman Schultz (; born September 27, 1966) is an American politician serving as the U.S. Representative for Florida's 23rd congressional district,
first elected to Congress in 2004. A Democrat, she is a past Chair of the Democratic National Committee.
</item 96>

<item 97>
Maynard Evans High School
Maynard Evans High School is a high school located in Orlando, Florida, United States, served by Orange County Public Schools. The school's name is often
shortened to "Evans High School" or "E-HIGH", and the mascot for the school are the Trojans.
</item 97>

<item 98>
Mary Hicks
Mary Hicks is a professor Emeritus at Florida State University, Tallahassee, Florida. Mary Ward Hicks taught at Florida State University for 30 years in the
Interdivisional Program of Marriage and the Family. Before coming to Florida State University in 1973, Hicks received the award of “Outstanding Educator of
America” in 1972. In 1974, in St. Louis, Hicks received the Ernest G. Osborne Teaching Award. Educated at the University of Idaho and the University of
California, Hicks received her PhD in Child Development from Pennsylvania State University.
</item 98>

<item 99>
Warren Hill (murderer)
Warren Hill (June 1960 – January 27, 2015) was a prisoner executed in Georgia in the United States. Hill was originally sentenced to life imprisonment for
shooting and killing his girlfriend, Myra Wright, in 1985. He was subsequently sentenced to death for killing his cellmate, Joseph Handspike. In 1990 Hill
killed Handspike in their cell by bludgeoning him to death with a wooden board studded with nails.
</item 99>

<item 100>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 100>
=== END ITEM id=9af819d5b5e605a7 ===

=== ITEM id=41665cd09eb9b433 ===
Gold sentences and facts:
Sentence 0: Thrill of a Lifetime is the second album (and the last to feature Mark Free on vocals) by the American hard rock band King Kobra, released in 1986 by Capitol Records. The album features "Iron Eagle (Never Say Die)", the theme song of the 1986 film "Iron Eagle".
  Fact 0.0: Thrill of a Lifetime is the second album by King Kobra.
  Fact 0.1: Thrill of a Lifetime is the last album to feature Mark Free on vocals.
  Fact 0.2: King Kobra is an American hard rock band.
  Fact 0.3: Thrill of a Lifetime was released in 1986 by Capitol Records.
  Fact 0.4: Thrill of a Lifetime features 'Iron Eagle (Never Say Die)'.
  Fact 0.5: 'Iron Eagle (Never Say Die)' is the theme song of the 1986 film 'Iron Eagle'.
Sentence 1: King Kobra III, released in 1988 on New Renaissance Records, was the first and last album by the Edwards, Michael-Phillips, Northrup, Hart and Appice line-up of King Kobra. After the demise of the original line-up, remaining members Carmine Appice and David Michael-Phillips teamed up with Johnny Edwards, Jeff Northrup and Larry Hart, all 3 members of the Sacramento, CA band Northrup at the time.
  Fact 1.0: King Kobra III was released in 1988 on New Renaissance Records.
  Fact 1.1: King Kobra III was the first and last album by the Edwards, Michael-Phillips, Northrup, Hart and Appice line-up of King Kobra.
  Fact 1.2: After the demise of the original King Kobra line-up, Carmine Appice and David Michael-Phillips teamed up with Johnny Edwards, Jeff Northrup and Larry Hart.
  Fact 1.3: Johnny Edwards, Jeff Northrup and Larry Hart were all 3 members of the Sacramento, CA band Northrup at the time.

Retrieved items:
<item 1>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 1>

<item 2>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 2>

<item 3>
Thrill of a Lifetime
Thrill of a Lifetime is a television reality series (before that term was coined) created by Sidney M. Cohen (who also directed many of the episodes) and Willie
Stein. It was telecast from 1981 to 1988 in Canada on the CTV network. "Thrill of a Lifetime" gave viewers the chance to live their dreams, with thrills ranging
from daredevil adventures to the romantic. The program was hosted by Doug Paulson, with Teri Austin joining as co-host later in its run. One of the program's
more notable episodes was in its first season, when it arranged for an aspiring model named Shannon Tweed to pose for Playboy, which led to her becoming 1982's
Playmate of the Year and launching an acting career.
</item 3>

<item 4>
The Thrill of It All (Sam Smith album)
The Thrill of It All is the second studio album by English singer and songwriter Sam Smith. It was released on 3 November 2017 through Capitol Records.
</item 4>

<item 5>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 5>

<item 6>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 6>

<item 7>
King Kobra III
King Kobra III, released in 1988 on New Renaissance Records, was the first and last album by the Edwards, Michael-Phillips, Northrup, Hart and Appice line-up of
King Kobra. After the demise of the original line-up, remaining members Carmine Appice and David Michael-Phillips teamed up with Johnny Edwards, Jeff Northrup
and Larry Hart, all 3 members of the Sacramento, CA band Northrup at the time.
</item 7>

<item 8>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 8>

<item 9>
Thrill of a Lifetime (album)
Thrill of a Lifetime is the second album (and the last to feature Mark Free on vocals) by the American hard rock band King Kobra, released in 1986 by Capitol
Records. The album features "Iron Eagle (Never Say Die)", the theme song of the 1986 film "Iron Eagle".
</item 9>

<item 10>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 10>
=== END ITEM id=41665cd09eb9b433 ===
