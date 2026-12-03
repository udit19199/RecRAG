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

This file has 1 items.

=== ITEM id=772a8cb974086fa7 ===
Gold sentences and facts:
Sentence 0: Other capital crimes include: the use of a weapon of mass destruction resulting in death, espionage, terrorism, certain violations of the Geneva Conventions that result in the death of one or more persons, and treason at the federal level; aggravated rape in Louisiana, Florida, and Oklahoma; extortionate kidnapping in Oklahoma; aggravated kidnapping in Georgia, Idaho, Kentucky and South Carolina; aircraft hijacking in Alabama and Mississippi; assault by an escaping capital felon in Colorado; armed robbery in Georgia; drug trafficking resulting in a person's death in Florida; train wrecking which leads to a person's death, and perjury which leads to a person's death in California, Colorado, Idaho and Nebraska.
  Fact 0.0: Other capital crimes include the use of a weapon of mass destruction resulting in death.
  Fact 0.1: Other capital crimes include espionage.
  Fact 0.2: Other capital crimes include terrorism.
  Fact 0.3: Other capital crimes include certain violations of the Geneva Conventions that result in the death of one or more persons.
  Fact 0.4: Other capital crimes include treason at the federal level.
  Fact 0.5: Aggravated rape is a capital crime in Louisiana, Florida, and Oklahoma.
  Fact 0.6: Extortionate kidnapping is a capital crime in Oklahoma.
  Fact 0.7: Aggravated kidnapping is a capital crime in Georgia, Idaho, Kentucky, and South Carolina.
  Fact 0.8: Aircraft hijacking is a capital crime in Alabama and Mississippi.
  Fact 0.9: Assault by an escaping capital felon is a capital crime in Colorado.
  Fact 0.10: Armed robbery is a capital crime in Georgia.
  Fact 0.11: Drug trafficking resulting in a person's death is a capital crime in Florida.
  Fact 0.12: Train wrecking which leads to a person's death is a capital crime in California, Colorado, Idaho, and Nebraska.
  Fact 0.13: Perjury which leads to a person's death is a capital crime in California, Colorado, Idaho, and Nebraska.
Sentence 1: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 1.0: Atlanta is the largest municipality by population in Georgia.
  Fact 1.1: Atlanta has 420,003 residents.
  Fact 1.2: Edge Hill is the smallest municipality by population in Georgia.
  Fact 1.3: Edge Hill has 24 residents.
  Fact 1.4: Augusta is the largest municipality by land area in Georgia.
  Fact 1.5: Augusta is a consolidated city-county.
  Fact 1.6: Augusta spans 302.47 sq mi (783.4 km).
  Fact 1.7: Edge Hill and Santa Claus are tied for the smallest municipality by land area in Georgia.
  Fact 1.8: Edge Hill spans 0.18 sq mi (0.47 km).
  Fact 1.9: Santa Claus spans 0.18 sq mi (0.47 km).
Sentence 2: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 2.0: Alpena Power Company is a public utility company.
  Fact 2.1: Alpena Power Company provides electricity to most of Alpena County, Michigan.
  Fact 2.2: Alpena Power Company provides electricity to southeastern Presque Isle County.
  Fact 2.3: Alpena Power Company provides electricity to the village of Hillman, in Montmorency County.
  Fact 2.4: The headquarters of Alpena Power Company are located in Alpena, Michigan.
  Fact 2.5: Alpena Power Company was founded in 1881.
  Fact 2.6: Alpena Power Company was founded by George N. Fletcher.
Sentence 3: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 3.0: Sno*Drift is a rally racing event.
  Fact 3.1: Sno*Drift is held annually in Montmorency County, Michigan.
  Fact 3.2: Sno*Drift has headquarters in Atlanta, Michigan.
  Fact 3.3: Sno*Drift is currently the first Rally America National Rally Championship event of the season.
  Fact 3.4: Sno*Drift is currently organized into three distinct rallies.
  Fact 3.5: One of Sno*Drift's three rallies is the national championship event covering both days of rallying.
  Fact 3.6: Two of Sno*Drift's three rallies are regional rally events, each covering one of the two days.
  Fact 3.7: Competitors may be entered in any or all of Sno*Drift's events simultaneously.

Retrieved items:
<item 1>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 1>

<item 2>
Capital punishment in the United States
Previous post-Furman mass clemencies took place in 1986 in New Mexico, when Governor Toney Anaya commuted all death sentences because of his personal opposition
to the death penalty. In 1991, outgoing Ohio Governor Dick Celeste commuted the sentences of eight prisoners, among them all four women on the state's death
row. And during his two terms (1979–1987) as Florida's Governor, Bob Graham, although a strong death penalty supporter who had overseen the first post-Furman
involuntary execution as well as 15 others, agreed to commute the sentences of six people on the grounds of "possible innocence" or "disproportionality."
</item 2>

<item 3>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 3>

<item 4>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 4>

<item 5>
List of counties in Maine
This is a list of the sixteen counties in the U.S. state of Maine. Before statehood, Maine was officially part of the state of Massachusetts and was called the
District of Maine. Maine was granted statehood on March 15, 1820 as part of the Missouri Compromise. Nine of the sixteen counties had their borders defined
while Maine was still part of Massachusetts, and hence are older than the state itself. Even after 1820, the exact location of the northern border of Maine was
disputed with Britain, until the question was settled and the northern counties signed their final official form, the Webster - Ashburton Treaty, signed in
1842. Almost all of Aroostook County was disputed land until the treaty was signed.
</item 5>

<item 6>
Capital punishment in the United States
Puerto Rico's constitution expressly forbids capital punishment, stating "The death penalty shall not exist", setting it apart from all U.S. states and
territories other than Michigan, which also has a constitutional prohibition (eleven other states and the District of Columbia have abolished capital punishment
through statutory law). However, capital punishment is still applicable to offenses committed in Puerto Rico, if they fall under the jurisdiction of the federal
government, though federal death penalty prosecutions there have generated significant controversy.
</item 6>

<item 7>
Capital punishment in the United States
Capital punishment is a legal penalty in the United States, currently used by 31 states and the federal government. Its existence can be traced to the beginning
of the American colonies. The United States is the only Western country currently applying the death penalty, one of 57 countries worldwide applying it, and was
the first to develop lethal injection as a method of execution, which has since been adopted by five other countries.
</item 7>

<item 8>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 8>

<item 9>
Las Cruces, New Mexico
Las Cruces, also known as ``The City of the Crosses '', is the seat of Doña Ana County, New Mexico, United States. As of the 2010 census the population was
97,618, and in 2015 the estimated population was 101,643, making it the second largest city in the state, after Albuquerque. Las Cruces is the largest city in
both Doña Ana County and southern New Mexico. The Las Cruces metropolitan area had an estimated population of 213,676 in 2014. It is the principal city of a
metropolitan statistical area which encompasses all of Doña Ana County and is part of the larger El Paso -- Las Cruces combined statistical area.
</item 9>

<item 10>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 10>

<item 11>
Oklahoma City
Oklahoma City is the principal city of the eight-county Oklahoma City Metropolitan Statistical Area in Central Oklahoma and is the state's largest urbanized
area. Based on population rank, the metropolitan area was the 42nd largest in the nation as of 2012.
</item 11>

<item 12>
Texas
Houston is the most populous city in Texas and the fourth largest in the U.S., while San Antonio is the second most populous in the state and seventh largest in
the U.S. Dallas -- Fort Worth and Greater Houston are the fourth and fifth largest metropolitan statistical areas in the country, respectively. Other major
cities include Austin, the second most populous state capital in the U.S., and El Paso. Texas is nicknamed ``The Lone Star State ''to signify its former status
as an independent republic, and as a reminder of the state's struggle for independence from Mexico. The`` Lone Star'' can be found on the Texas state flag and
on the Texan state seal. The origin of Texas's name is from the word ``Tejas, ''which means`` friends'' in the Caddo language.
</item 12>

<item 13>
New York City
In 2014, the city had an estimated population density of 27,858 people per square mile (10,756/km²), rendering it the most densely populated of all
municipalities housing over 100,000 residents in the United States; however, several small cities (of fewer than 100,000) in adjacent Hudson County, New Jersey
are more dense overall, as per the 2000 Census. Geographically co-extensive with New York County, the borough of Manhattan's population density of 71,672 people
per square mile (27,673/km²) makes it the highest of any county in the United States and higher than the density of any individual American city.
</item 13>

<item 14>
South Cotabato
General Santos, located on the shores of Sarangani Bay, is the most populous city in the region, but is governed independently from the province. The province
of Sarangani used to be part of South Cotabato until it was made an independent province in 1992.
</item 14>

<item 15>
Raid on Richmond
Prior to the beginning of the raid, Thomas Jefferson, the then - Governor of Virginia, had moved the capital of Virginia from Williamsburg to Richmond, because
of its strategically central, defensible location. In the event of an attack, Jefferson moved all of the town's military supplies to a foundry five miles
outside of Richmond. Little did Jefferson know how big of an attack would soon follow.
</item 15>

<item 16>
Ramapo, New York
Ramapo is a town in Rockland County, New York, United States. It was originally formed as New Hampstead, in 1791, and became Ramapo in 1828. It shares its name
with the Ramapo River. As of the 2010 census, Ramapo had a total population of 126,595. If Ramapo were incorporated as a city, it would be the sixth-largest
city in the state of New York.
</item 16>

<item 17>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 17>

<item 18>
Charleston, South Carolina
Charleston is the oldest and largest city in the U.S. state of South Carolina, the county seat of Charleston County, and the principal city in the Charleston --
North Charleston -- Summerville Metropolitan Statistical Area. The city lies just south of the geographical midpoint of South Carolina's coastline and is
located on Charleston Harbor, an inlet of the Atlantic Ocean formed by the confluence of the Ashley and Cooper rivers. Charleston had an estimated population of
134,385 in 2016. The estimated population of the Charleston metropolitan area, comprising Berkeley, Charleston, and Dorchester counties, was 761,155 residents
in 2016, the third - largest in the state and the 78th - largest metropolitan statistical area in the United States.
</item 18>

<item 19>
Elk Point, South Dakota
As of the census of 2010, there were 1,963 people, 770 households, and 505 families residing in the city. The population density was 1,443.4 inhabitants per
square mile (557.3/km2). There were 830 housing units at an average density of 610.3 per square mile (235.6/km2). The racial makeup of the city was 97.0% White,
0.3% African American, 0.6% Native American, 0.2% Asian, 0.8% from other races, and 1.2% from two or more races. Hispanic or Latino of any race were 1.5% of the
population.
</item 19>

<item 20>
Mississippi
Mississippi ( (listen)) is a state located in the southeastern region of the United States. Mississippi is the 32nd largest and 34th-most populous of the 50
United States. Mississippi is bordered to north by Tennessee, to the east by Alabama, to the south by the Gulf of Mexico, to the southwest by Louisiana, and to
the northwest by Arkansas.  Mississippi's western boundary is largely defined by the Mississippi River.  Jackson is both the state's capital and largest city.
Greater Jackson, with an estimated population of 580,166 in 2018, is the most populous metropolitan area in Mississippi and the 95th-most populous in the United
States.
</item 20>

<item 21>
Capital punishment in the United States
The method of execution of federal prisoners for offenses under the Violent Crime Control and Law Enforcement Act of 1994 is that of the state in which the
conviction took place. If the state has no death penalty, the judge must choose a state with the death penalty for carrying out the execution. For offenses
under the Drug Kingpin Act of 1988, the method of execution is lethal injection. The Federal Correctional Complex in Terre Haute, Indiana is currently the home
of the only death chamber for federal death penalty recipients in the United States, where inmates are put to death by lethal injection. The complex has so far
been the only location used for federal executions post-Gregg. Timothy McVeigh and Juan Garza were put to death in June 2001, and Louis Jones, Jr. was put to
death on March 18, 2003.
</item 21>

<item 22>
Capital punishment in Oregon
In 1984, Measure 6 amended the state constitution to once more make the death penalty legal. Measure 7, a statutory measure passed in the same year, required a
separate sentencing hearing before a jury in cases of aggravated murder.
</item 22>

<item 23>
Fremont Correctional Facility
Fremont Correctional Facility (FCF) is a state prison located in the East Canon prison complex in Fremont County, just east of Canon City, Colorado.
</item 23>

<item 24>
Capital punishment in the United States
Other capital crimes include: the use of a weapon of mass destruction resulting in death, espionage, terrorism, certain violations of the Geneva Conventions
that result in the death of one or more persons, and treason at the federal level; aggravated rape in Louisiana, Florida, and Oklahoma; extortionate kidnapping
in Oklahoma; aggravated kidnapping in Georgia, Idaho, Kentucky and South Carolina; aircraft hijacking in Alabama and Mississippi; assault by an escaping capital
felon in Colorado; armed robbery in Georgia; drug trafficking resulting in a person's death in Florida; train wrecking which leads to a person's death, and
perjury which leads to a person's death in California, Colorado, Idaho and Nebraska.
</item 24>

<item 25>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 25>

<item 26>
Río Rico, Tamaulipas
Río Rico is a town located along the Rio Grande river in the Mexican state of Tamaulipas. It is notable for its partial occupation of the Horcón Tract, a piece
of land ceded by the United States to Mexico in 1977 under the terms of the Boundary Treaty of 1970.
</item 26>

<item 27>
Colorado Springs, Colorado
Colorado Springs is a home rule municipality that is the largest city by area in Colorado as well as the county seat and the most populous municipality of El
Paso County, Colorado, United States. Colorado Springs is located in the east central portion of the state. It is situated on Fountain Creek and is located 60
miles (97 km) south of the Colorado State Capitol in Denver.
</item 27>

<item 28>
Greenville County, South Carolina
Greenville County is a county located in the state of South Carolina, in the United States. As of the 2010 census, the population was 451,225, making it the
most populous county in the state. In 2017, the estimated population of the county was 506,837. Its county seat is Greenville. The county is also home to the
Greenville County School District, the largest school system in South Carolina. County government is headquartered at Greenville County Square.
</item 28>

<item 29>
List of U.S. states by the number of billionaires
Rank State / Region Number of billionaires California 124 New York 93 Florida 44 5 Illinois 17 Texas 48 5 Connecticut 17 7 Washington 13 11 Pennsylvania 10 15
Wisconsin 9 13 Arizona 9 25 Virginia 5 23 Minnesota 5 9 Colorado 10 10 Massachusetts 10 29 North Carolina 16 Wyoming 9 33 Hawaii 51 Washington, D.C. 8 Michigan
11 12 Tennessee 10 19 New Jersey 8 14 Georgia (U.S. state) 9 24 Oklahoma 5 45 Alaska 0 38 New Hampshire 21 Ohio 6 32 Oregon 22 Arkansas 5 17 Maryland 8 42 Utah
26 Indiana 31 Nebraska 50 Vermont 0 27 Montana 30 Kansas 39 Rhode Island 34 Iowa 40 South Carolina 35 Kentucky 20 Missouri 6 36 Louisiana 43 West Virginia 49
North Dakota 0 28 Idaho 18 Nevada 8 37 Maine 41 South Dakota 47 Mississippi 0 48 New Mexico 0 44 Alabama 0 46 Delaware 0 -- Total United States 525
</item 29>

<item 30>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 30>

<item 31>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 31>

<item 32>
Carroll Lee Cropper Bridge
The Carroll Lee Cropper Bridge is a continuous steel arch-shaped truss bridge over the Ohio River between Indiana and Kentucky. Built in 1977, the four-lane
arched truss span provides a western Ohio River crossing for the Interstate 275 beltway around the Cincinnati area. The section of Interstate 275 on the Cropper
bridge is the only Interstate highway in the Cincinnati, Ohio area that goes between Indiana and Kentucky. The bridge is the only highway bridge crossing for
west of the Cincinnati downtown area. The Markland Locks and Dam, which carries Indiana State Road 101 and Kentucky Route 1039, is south and west of the Cropper
Bridge.
</item 32>

<item 33>
Ramsey Crossing, California
Ramsey Crossing is an unincorporated community in Placer County, California. Ramsey Crossing is located in Long Canyon, north of Devil Peak. It lies at an
elevation of 3681 feet (1122 m).
</item 33>

<item 34>
Jacksonville, Florida
Jacksonville is the largest city by population in the U.S. state of Florida, and the largest city by area in the contiguous United States. It is the county seat
of Duval County, with which the city government consolidated in 1968. Consolidation gave Jacksonville its great size and placed most of its metropolitan
population within the city limits; with an estimated population of 853,382 in 2014, it is the most populous city proper in Florida and the Southeast, and the
12th most populous in the United States. Jacksonville is the principal city in the Jacksonville metropolitan area, with a population of 1,345,596 in 2010.
</item 34>

<item 35>
Capital punishment in the United States
In New Jersey and Illinois, all death row inmates had their sentences commuted to life in prison without parole when the death penalty repeal bills were signed
into law. In Maryland, Governor Martin O'Malley commuted the state's four remaining death sentences to life in prison without parole in January 2015. While the
bill repealing capital punishment in Connecticut was not retroactive, the Connecticut Supreme Court ruled in 2015 in State v. Santiago that the legislature's
decision to prospectively abolish capital punishment rendered it an offense to "evolving standards of decency," thus commuting the sentences of the 11 men
remaining on death row to life in prison without parole. New Mexico may yet execute two condemned inmates sentenced prior to abolition, and Nebraska has ten
death row inmates who may still be executed despite abolition.
</item 35>

<item 36>
Peggy Littleton
Peggy "Peg" Littleton is the county commissioner for Colorado Springs, Colo., the second-largest city in Colorado and the 41st-largest city in the United
States. Her Commissioner District 5 is a jurisdiction of El Paso County, Colo., the state's most populous county.
</item 36>

<item 37>
Capitan, New Mexico
Capitan is a village in Lincoln County, New Mexico, United States, located north of the Lincoln National Forest between the Capitan and Sacramento Mountains at
an elevation of 6,530 feet (1,990 m). The population was 1,443 at the 2000 census. Capitan was founded in the 1890s and incorporated in 1941.
</item 37>

<item 38>
Lockridge, Iowa
Lockridge is a city in Jefferson County, Iowa, United States. The population was 268 at the 2010 census. Lockridge was one of the communities considered for the
county seat in 1839, but lost out to Fairfield, Iowa.
</item 38>

<item 39>
Maxwell Land Grant
The Maxwell Land Grant, also known as the Beaubien-Miranda Land Grant, was a Mexican land grant in Colfax County, New Mexico and part of adjoining Las Animas
County, Colorado. This 1841 land grant was one of the largest contiguous private landholdings in the history of the United States. The New Mexico towns of
Cimarron, Colfax, Dawson, Elizabethtown, French, Lynn, Maxwell, Miami, Raton, Rayado, Springer, Ute Park and Vermejo Park, came to be located within the grant,
as well as numerous other towns that are now ghost towns.
</item 39>

<item 40>
Capital punishment in California
On July 16, 2014, federal judge Cormac J. Carney of the United States District Court ruled that California's death penalty system is unconstitutional because it
is arbitrary and plagued with delay. The state has not executed a prisoner since 2006. The judge stated that the current system violates the Eighth Amendment's
ban on cruel and unusual punishment by imposing a sentence that ``no rational jury or legislature could ever impose: life in prison, with the remote possibility
of death. ''
</item 40>

<item 41>
Mecklenburg County, North Carolina
Mecklenburg County is a county located on the border in the southwestern part of the state of North Carolina, in the United States. As of the 2010 census, the
population was 919,628. It increased to 1,034,070 as of the 2015 estimate, making it the most populous county in North Carolina and the first county in the
Carolinas to surpass 1 million in population. Its county seat and largest city is Charlotte.
</item 41>

<item 42>
West Mineral, Kansas
West Mineral is a city in Cherokee County, Kansas, United States. It is the home of Big Brutus, the second largest electric shovel in the world. As of the 2010
census, the city population was 185.
</item 42>

<item 43>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 43>

<item 44>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2016, the city's estimated population was
304,442. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.52 million
residents.
</item 44>

<item 45>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 45>

<item 46>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 46>

<item 47>
North Holland
The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of
North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
</item 47>

<item 48>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 48>

<item 49>
Oklahoma City
Oklahoma City is the capital and largest city of the state of Oklahoma. The county seat of Oklahoma County, the city ranks 27th among United States cities in
population. The population grew following the 2010 Census, with the population estimated to have increased to 620,602 as of July 2014. As of 2014, the Oklahoma
City metropolitan area had a population of 1,322,429, and the Oklahoma City-Shawnee Combined Statistical Area had a population of 1,459,758 (Chamber of
Commerce) residents, making it Oklahoma's largest metropolitan area. Oklahoma City's city limits extend into Canadian, Cleveland, and Pottawatomie counties,
though much of those areas outside of the core Oklahoma County area are suburban or rural (watershed). The city ranks as the eighth-largest city in the United
States by land area (including consolidated city-counties; it is the largest city in the United States by land area whose government is not consolidated with
that of a county or borough).
</item 49>

<item 50>
Richhill Township, Greene County, Pennsylvania
Richhill Township is a township in Greene County, Pennsylvania, United States. The population was 896 at the 2010 census, down from 1,062 at the 2000 census.
Ryerson Station State Park is a Pennsylvania state park on Duke Lake in the township.
</item 50>

<item 51>
Crockett County
Crockett County is the name of two counties in the United States, both named for frontiersman and politician Davy Crockett:
</item 51>

<item 52>
Virginia, Lempira
Virginia is located in Lempira Honduras and shares a border with El Salvador. Many Virginians travel to El Salvador to do their shopping, because the Honduran
cities are far away from Virginia.
</item 52>

<item 53>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 53>

<item 54>
Chihuahua (state)
The state has one city with a population exceeding one million: Ciudad Juárez. Ciudad Juárez is ranked eighth most populous city in the country and Chihuahua
City was ranked 16th most populous in Mexico. Chihuahua (along with Baja California) is the only state in Mexico to have two cities ranked in the top 20 most
populated. El Paso and Ciudad Juárez comprise one of the largest binational metropolitan areas in the world with a combined population of 2.4 million. In fact,
Ciudad Juárez is one of the fastest growing cities in the world in spite of the fact that it is "the most violent zone in the world outside of declared war
zones". For instance, a few years ago the Federal Reserve Bank of Dallas published that in Ciudad Juárez "the average annual growth over the 10-year period
1990–2000 was 5.3 percent. Juárez experienced much higher population growth than the state of Chihuahua and than Mexico as a whole".
</item 54>

<item 55>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 55>

<item 56>
New Albin, Iowa
New Albin is a city in Iowa Township, Allamakee County, Iowa, United States. It is the farthest northeast town in Iowa, located on the Mississippi River and the
Minnesota border. The population was 522 at the 2010 census.
</item 56>

<item 57>
The Bronx
Like other neighborhoods in New York City, the South Bronx has no official boundaries. The name has been used to represent poverty in the Bronx and applied to
progressively more northern places so that by the 2000s Fordham Road was often used as a northern limit. The Bronx River more consistently forms an eastern
boundary. The South Bronx has many high-density apartment buildings, low income public housing complexes, and multi-unit homes. The South Bronx is home to the
Bronx County Courthouse, Borough Hall, and other government buildings, as well as Yankee Stadium. The Cross Bronx Expressway bisects it, east to west. The South
Bronx has some of the poorest neighborhoods in the country, as well as very high crime areas.
</item 57>

<item 58>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 58>

<item 59>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 59>

<item 60>
Yuma, Colorado
The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010
census.
</item 60>

<item 61>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2017, the city's estimated population was
309,180. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.6 million
residents.
</item 61>

<item 62>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 62>

<item 63>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 63>

<item 64>
Montana
Montana has a larger Native American population numerically and percentage-wise than most U.S. states. Although the state ranked 45th in population (according
to the 2010 U.S. Census), it ranked 19th in total native people population. Native people constituted 6.5 percent of the state's total population, the sixth
highest percentage of all 50 states. Montana has three counties in which Native Americans are a majority: Big Horn, Glacier, and Roosevelt. Other counties with
large Native American populations include Blaine, Cascade, Hill, Missoula, and Yellowstone counties. The state's Native American population grew by 27.9 percent
between 1980 and 1990 (at a time when Montana's entire population rose just 1.6 percent), and by 18.5 percent between 2000 and 2010. As of 2009, almost
two-thirds of Native Americans in the state live in urban areas.
</item 64>

<item 65>
Tallahassee, Florida
Tallahassee / ˌtæləˈhæsi / is the capital of the U.S. state of Florida. It is the county seat and only incorporated municipality in Leon County. Tallahassee
became the capital of Florida, then the Florida Territory, in 1824. In 2016, the population was 190,894, making it the 7th - largest city in the U.S state of
Florida, and the 126th - largest city in the United States. The population of the Tallahassee metropolitan area was 379,627 as of 2016. Tallahassee is the
largest city in the Florida Panhandle region, and the main center for trade and agriculture in the Florida Big Bend and Southwest Georgia regions.
</item 65>

<item 66>
Central Prison
Central Prison is a prison operated by the North Carolina Department of Correction (NCDOC) in Raleigh, North Carolina. The prison, west of Downtown Raleigh, is
on of land and is bounded by a double wire fence with a razor ribbon on top. NCDOC describes the original building as "castle-like."
</item 66>

<item 67>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 67>

<item 68>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 68>

<item 69>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 69>

<item 70>
Crime in the United States
United States Crime rates * (2016) Violent crimes Homicide 5.3 Robbery 102.8 Aggravated assault 248.5 Total violent crime 386.3 Property crimes Burglary 468.9
Larceny - theft 1,745.0 Motor vehicle theft 236.9 Total property crime 2,450.7 Notes * Number of reported crimes per 100,000 population. Estimated total
population: 323,127,513. In 2013 the FBI modified the definition of rape. Source: Crime in the United States by Volume and Rate per 100,000 Inhabitants, 1997 --
2016 (Table 1)
</item 70>

<item 71>
Capital punishment in the United States
Congress acted defiantly toward the Supreme Court by passing the Drug Kingpin Act of 1988 and the Federal Death Penalty Act of 1994 that made roughly fifty
crimes punishable by death, including crimes that do not always involve the death of someone. Such non-death capital offenses include treason, espionage (spying
for another country), and high-level drug trafficking. Since no one has yet been sentenced to death for such non-death capital offenses, the Supreme Court has
not ruled on their constitutionality.
</item 71>

<item 72>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 72>

<item 73>
Capital punishment in the United States
Capital punishment is a legal penalty in the United States, currently used by 31 states, the federal government, and the military. Its existence can be traced
to the beginning of the American colonies. The United States is the only Western country currently applying the death penalty, one of 54 countries worldwide
applying it, and was the first to develop lethal injection as a method of execution, which has since been adopted by five other countries.
</item 73>

<item 74>
Capital punishment in the United States
Several states have never had capital punishment, the first being Michigan, which abolished it shortly after entering the Union. (However, the United States
government executed Tony Chebatoris at the Federal Correctional Institution in Milan, Michigan in 1938.) Article 4, Section 46 of Michigan's fourth Constitution
(ratified in 1963; effective in 1964) prohibits any law providing for the penalty of death. Attempts to change the provision have failed. In 2004, a
constitutional amendment proposed to allow capital punishment in some circumstances failed to make it on the November ballot after a resolution failed in the
legislature and a public initiative failed to gather enough signatures.
</item 74>

<item 75>
Trial of Daniel Dean
The Daniel Dean Trial of Scott County, Virginia was a trial that took place in the town of Estiville (Gate City), Virginia in July 1877. What makes this trial
unique is that it was the first and only time that an individual was convicted of murder in the state of Virginia based solely on circumstantial evidence.
</item 75>

<item 76>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 76>

<item 77>
Capital punishment in the United States
As of November 2008, there is only one person on death row facing capital punishment who has not been convicted of murder. Demarcus Sears remains under a death
sentence in Georgia for the crime of "kidnapping with bodily injury." Sears was convicted in 1986 for the kidnapping and bodily injury of victim Gloria Ann
Wilbur. Wilbur was kidnapped and beaten in Georgia, raped in Tennessee, and murdered in Kentucky. Sears was never charged with the murder of Wilbur in Kentucky,
but was sentenced to death by a jury in Georgia for "kidnapping with bodily injury."
</item 77>

<item 78>
List of capitals in the United States
Washington, D.C. is the current federal capital city of the United States, as it has been since 1800. Each U.S. state has its own capital city, as do many of
its Insular areas. Historically, most states have not changed their capital city since becoming a state, but the capital cities of their respective preceding
colonies, territories, kingdoms, and republics typically changed multiple times. There have also been other governments within the current borders of the United
States with their own capitals, such as the Republic of Texas, Native American nations, and other unrecognized governments.
</item 78>

<item 79>
Pennsylvania
Pennsylvania is the 33rd - largest state by area, and the 6th-most populous state according to the last official US census count in 2010. It is the 9th-most
densely populated of the 50 states. Pennsylvania's two most populous cities are Philadelphia (1,567,872), and Pittsburgh (303,625). The state capital and its
10th largest city is Harrisburg. Pennsylvania has 140 miles (225 km) of waterfront along Lake Erie and the Delaware Estuary.
</item 79>

<item 80>
Detroit
Detroit (/dᵻˈtrɔɪt/) is the most populous city in the U.S. state of Michigan, the fourth-largest city in the Midwest and the largest city on the United
States–Canada border. It is the seat of Wayne County, the most populous county in the state. Detroit's metropolitan area, known as Metro Detroit, is home to 5.3
million people, making it the fourteenth-most populous metropolitan area in the United States and the second-largest in the Midwestern United States (behind
Chicago). It is a major port on the Detroit River, a strait that connects the Great Lakes system to the Saint Lawrence Seaway. The City of Detroit anchors the
second-largest economic region in the Midwest, behind Chicago, and the thirteenth-largest in the United States.
</item 80>

<item 81>
True Grit (1969 film)
Frank Ross (John Pickard) is murdered by his hired hand, Tom Chaney (Jeff Corey). Ross's young daughter, Mattie (Kim Darby), travels to Fort Smith, Arkansas,
where she hires aging U.S. Marshal Reuben ``Rooster ''J. Cogburn (John Wayne) to bring Chaney in, raising his fee by shrewdly horse trading with Colonel
Stonehill (Strother Martin). Mattie has heard that Cogburn has`` true grit.'' She gives him a payment to track and capture Chaney, who has taken up with outlaw
``Lucky ''Ned Pepper (Robert Duvall) in Indian Territory (modern - day Oklahoma).
</item 81>

<item 82>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 82>

<item 83>
Correll, Minnesota
Correll is a city in Big Stone County, Minnesota, United States. The population was 34 at the 2010 census. Correll was likely named for a railroad official.
</item 83>

<item 84>
Missouri
Missouri is landlocked and borders eight different states as does its neighbor, Tennessee. No state in the U.S. touches more than eight. Missouri is bounded by
Iowa on the north; by Illinois, Kentucky, and Tennessee across the Mississippi River on the east; on the south by Arkansas; and by Oklahoma, Kansas, and
Nebraska (the last across the Missouri River) on the west. Whereas the northern and southern boundaries are straight lines, the Missouri Bootheel protrudes
southerly into Arkansas. The two largest rivers are the Mississippi (which defines the eastern boundary of the state) and the Missouri River (which flows from
west to east through the state) essentially connecting the two largest metros of Kansas City and St. Louis.
</item 84>

<item 85>
Jersey City, New Jersey
Jersey City is the second-most - populous city in the U.S. state of New Jersey, after Newark. It is the seat of Hudson County as well as the county's largest
city. As of 2016, the Census Bureau's Population Estimates Program calculated that Jersey City's population was 264,152, with the largest population increase of
any municipality in New Jersey since 2010, an increase of about 6.7% from the 2010 United States Census, when the city's population was at 247,597, ranking the
city the 77th - largest in the nation.
</item 85>

<item 86>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 86>

<item 87>
Washington State Prison
Washington State Prison is located in Davisboro in Washington County, Georgia. It is a facility for a maximum of 1548 adult male inmates at minimum and medium
security. It is a part of the Georgia Department of Corrections.
</item 87>

<item 88>
Charleston, South Carolina
Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the
post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more
easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations,
to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market
workers, and laborers.
</item 88>

<item 89>
New York (state)
Both the Dutch and the British imported African slaves as laborers to the city and colony; New York had the second - highest population of slaves after
Charleston, South Carolina. Slavery was extensive in New York City and some agricultural areas. The state passed a law for the gradual abolition of slavery soon
after the Revolutionary War, but the last slave in New York was not freed until 1827.
</item 89>

<item 90>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 90>

<item 91>
Arlington, Texas
According to the U.S. Census Bureau's estimate, the city had a population of 396,394 in 2017, making it the second-largest city in the county (after Fort Worth)
and the third-largest in the metropolitan area. Arlington is the forty-eighth-most populous city in the United States, the seventh-most populous city in the
state of Texas, and the largest city in the state that is not a county seat.
</item 91>

<item 92>
Fort Davis, Texas
Fort Davis has the highest elevation above sea level of any county seat in Texas; the elevation is 5,050 feet.
</item 92>

<item 93>
Capital punishment in the United States
Within the context of the overall murder rate, the death penalty cannot be said to be widely or routinely used in the United States; in recent years the average
has been about one execution for about every 700 murders committed, or 1 execution for about every 325 murder convictions. However, 32 of the 50 states still
execute people. Among them, Alabama has the highest per capita rate of death sentences. This is due to judges overriding life imprisonment sentences and
imposing the death penalty. No other states allow this.
</item 93>

<item 94>
Capital punishment in the United States
The death penalty is sought and applied more often in some jurisdictions, not only between states but within states. A 2004 Cornell University study showed that
while 2.5 percent of murderers convicted nationwide were sentenced to the death penalty, in Nevada 6 percent were given the death penalty. Texas gave 2 percent
of murderers a death sentence, less than the national average. Texas, however, executed 40 percent of those sentenced, which was about four times higher than
the national average. California had executed only 1 percent of those sentenced.
</item 94>

<item 95>
Harrisburg, South Dakota
As of the census of 2010, there were 4,089 people, 1,423 households, and 1,133 families residing in the city. The population density was 1,648.8 inhabitants per
square mile (636.6/km2). There were 1,507 housing units at an average density of 607.7 per square mile (234.6/km2). The racial makeup of the city was 96.8%
White, 0.5% African American, 0.2% Native American, 0.3% Asian, 0.2% from other races, and 2.0% from two or more races. Hispanic or Latino of any race were 1.3%
of the population.
</item 95>

<item 96>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 96>

<item 97>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 97>

<item 98>
Miramar, Tamaulipas
Miramar is a city near the southeastern tip of the state of Tamaulipas in Mexico. It is the largest city in the municipality of Altamira and third largest of
the Tampico Metropolitan Area. The city had a 2010 census population of 118,614, the seventh-largest community in the state, having passed Río Bravo since the
previous census.
</item 98>

<item 99>
Justice, West Virginia
Justice is a census-designated place in Mingo County, West Virginia, United States. Justice is located on U.S. Route 52 southeast of Gilbert. Justice has a post
office with ZIP code 24851. As of the 2010 census, its population was 412.
</item 99>

<item 100>
Capital punishment in the United States
Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it
was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death
penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984
joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial
rulings.
</item 100>
=== END ITEM id=772a8cb974086fa7 ===
