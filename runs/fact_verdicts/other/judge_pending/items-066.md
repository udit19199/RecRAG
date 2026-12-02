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

=== ITEM id=e18537a308ec7785 ===
Gold sentences and facts:
Sentence 0:  It is an annual event hosted by the Department of Urology at the University of Virginia, and the Charlottesville Track Club.
  Fact 0.0: The event is an annual event.
  Fact 0.1: The event is hosted by the Department of Urology at the University of Virginia.
  Fact 0.2: The event is hosted by the Charlottesville Track Club.
Sentence 1: Panera Bread Company is an American chain of bakery-café fast casual restaurants in the United States and Canada.
  Fact 1.0: Panera Bread Company is an American chain.
  Fact 1.1: Panera Bread Company operates bakery-café fast casual restaurants.
  Fact 1.2: Panera Bread Company's restaurants are in the United States.
  Fact 1.3: Panera Bread Company's restaurants are in Canada.

Retrieved items:
<item 1>
Panera Bread
Panera Bread Company is an American chain of bakery-café fast casual restaurants in the United States and Canada.

 Its headquarters are in Sunset Hills, Missouri, a suburb of St. Louis, and operates as Saint Louis Bread Company in the St. Louis metropolitan area.

 Offerings include soups, salads, pasta, sandwiches, specialty drinks, and bakery items.
</item 1>

<item 2>
Americana Manhasset
International fashion designer labels and luxury goods companies—Hermes, Dior, Cartier, Bottega Veneta, Chanel, Fendi, Gucci, Louis Vuitton, MaxMara, Celine,
Tiffany & Co., and Prada—maintain a total of more than 60 retail stores and restaurants on a 220000 sqft site surrounded by gardens designed by Oheme van
Sweden.

 Peter Marino is Americana Manhasset's master architect.
</item 2>

<item 3>
McAlister's Deli
McAlister's Deli is an American chain of fast casual restaurants founded in 1989 in Oxford, Mississippi by retired dentist Dr. Don Newcomb.

 There are currently over 400 locations in 26 states, ranging from Virginia in the East to Florida in the South to Arizona in West to Michigan in the North.

 The menu includes deli sandwiches, "Texas-size" spuds (baked potatoes), soups, salads, and desserts, as well as catering items such as sandwich trays and boxed
lunches.

 The chain is also known for its McAlister's Famous Sweet Tea, which is available by the glass or by the gallon.
</item 3>

<item 4>
William D. Steers
Dr. William D. Steers, August 19, 1955 – April 10, 2015, was a Paul Mellon professor and Chair of the Department of Urology at the School of Medicine of the
University of Virginia.

 Dr. Steers is past President of the American Board of Urology (ABU) and Editor of the "Journal of Urology".

 In 2003, the University of Virginia awarded Dr. Steers the Hovey Dabney Professorship.

 In 2004 Dr. Steers initiated the Charlottesville Men’s Four Miler road race in Virginia to raise funds for men’s health.

 Dr. Steers was a viticulturist aficionado, he co-owned Well Hung Vineyard in Charlottesville.

 He also authored YOURometer an iPhone app.

 used to record urological related symptoms.
</item 4>

<item 5>
Captain D's
Captain D’s is a U.S.-based chain of fast casual restaurants specializing in seafood.

 Captain D’s serves a wide variety of seafood that includes freshly prepared entrees and the company’s signature hand batter dipped fish, which is freshly
prepared.

 The restaurants also offer premium-quality grilled items such as shrimp and salmon, as well as hushpuppies, desserts and freshly brewed Southern-style sweet
tea.
</item 5>

<item 6>
Gino's Hamburgers
Gino's Hamburgers was a fast-food restaurant chain founded in Baltimore, Maryland, by Baltimore Colts defensive end Gino Marchetti and running back Alan Ameche,
along with their close friend Louis Fischer, in 1957.

 A new group of restaurants under the Gino's name involving some of the principals of the original chain was started in 2010.
</item 6>

<item 7>
Chipotle Mexican Grill
Chipotle Mexican Grill, Inc. ( ) is an American chain of fast casual restaurants in the United States, United Kingdom, Canada, Germany, and France, specializing
in tacos and Mission-style burritos. Its name derives from "chipotle", the Nahuatl name for a smoked and dried jalapeño chili pepper.

 The company trades on the New York Stock Exchange under the ticker symbol CMG.
</item 7>

<item 8>
1981 Pepsi Grand Slam
The 1981 Pepsi Grand Slam was a men's tennis tournament played on outdoor clay courts in Boca Raton, Florida, USA The event was part of the 1981 Volvo Grand
Prix circuit.

 It was the sixth edition of the tournament and was held from February 14 through February 15, 1981.

 Four–time winner and defending champion Björn Borg withdrew a day before the tournament began after coming down with the flu.

 He was replaced by Vitas Gerulaitis.

 John McEnroe won the singles title and $150,000 first prize money.
</item 8>

<item 9>
Chefette
Chefette Restaurants is the largest fast food restaurant chain based in the Caribbean island nation of Barbados.

 Currently operating throughout the island in 14 locations, Chefette is known for its broasted chicken meals as well as a local curried-'meat + vegetable'
(similar to the European Gyro) roll-up or wrap, locally known as a roti.

 Chefette was founded by a Trinidadian businessman named Assad John Haloute, who migrated to Barbados in 1971.

 In 1972, he opened the first Chefette Restaurant at Fontabelle, St. Michael.

 As the success of the chain grew over the next three decades, the restaurant chain continued its expansion.

 The company's trademark colours are yellow and purple.
</item 9>

<item 10>
List of fast food restaurant chains
The following is a list of notable current and former fast food restaurant chains, as distinct from fast casual restaurants (see List of casual dining
restaurant chains), coffeehouses (see List of coffeehouse chains), ice cream parlors (see List of ice cream parlor chains), and pizzerias (see List of pizza
chains).
</item 10>

<item 11>
Speedway Motorsports
Speedway Motorsports, Inc. (SMI) is an American corporation that owns and manages racing facilities that host NASCAR, IndyCar Series, NHRA, World of Outlaws and
other motor racing series.

 The company's headquarters are located at Charlotte Motor Speedway, in the suburbs of Charlotte, NC.

 SMI owns nine racing facilities with a combined seating capacity of approximately 885,000.

 In addition to operating racetracks, SMI owns Performance Racing Network (PRN), U.S. Legends Cars International, and co-owns Motorsports Authentics.
</item 11>

<item 12>
Bill Steers Men's 4-Miler
The Bill Steers Men's 4-Miler (formerly Charlottesville Men's Four Miler) is the only all men's run in the Charlottesville area.

 The race was rededicated as a tribute to William D. Steers in 2015.

 It is an annual event hosted by the Department of Urology at the University of Virginia, and the Charlottesville Track Club.

 The event has also been sponsored by Panera Bread, BMW of Charlottesville, Starbucks, Pepsi and the City of Charlottesville.

 The City of Charlottesville also hosts the Women's Four Miler to benefit the UVA Cancer Center Breast Care Program.

 The event, held continuously since 2004, was conceived by William D. Steers with the purpose of raising awareness on men's health issues; to encourage men to
take control of their health, and become more physically active.
</item 12>

<item 13>
Team Hole in the Wall
Team Hole in the Wall is an athletic fundraising initiative managed by the Hole in the Wall Gang Camp.

 Amateur athletes join up to raise a specified amount of funds and receive entrance to a marathon, bike ride or other athletic event in support of seriously ill
children served by The Hole in the Wall Gang Camp or one of its associated camps around the world.

 Established in 2005, Team Hole in the Wall offers entrance into more than two dozen marathons and cycling events, including the New York City Marathon, Boston
Marathon and AngelRide cycling event in Connecticut.

 New Canaan resident and Newman's Own Vice President of Marketing Michael “Mike” Havard ran in the ING New York City Marathon prior to 2004, but in that year he
decided to use his participation to raise funds for The Hole in the Wall Gang Camp, raising nearly $40,000.

 The next year, he served as captain of the first Team Hole in the Wall team of 40 runners, raising $150,000.

 The number of Team Hole in the Wall members and events has risen each year since.

 In 2010, more than 1,800 Team Hole in the Wall members are expected to participate in 20 athletic events.
</item 13>

<item 14>
Aladdin's Eatery
Aladdin's Eatery is a chain of franchised restaurants in the American Midwest and South-East, specializing in Lebanese cuisine.

 Adapted to American tastes, the sites are fast casual restaurants that also offer take out.
</item 14>

<item 15>
1982 U.S. Pro Indoor – Doubles
Marty Riessen and Sherwood Stewart were the defending champions, but Riessen did not participate this year.

 Stewart partnered Ferdi Taygan, finishing runner-up.
</item 15>

<item 16>
Brian MacLaren
Brian MacLaren (born 21 December 1943) is a Canadian sprinter.

 He competed in the men's 400 metres at the 1972 Summer Olympics.

 He finished second in the 1967 Pan American Games 4 × 400 metres relay (with Bill Crothers, Ross MacKenzie, and Robert McLaren) and third in the 1967 Pan
American Games 800 metres.

 He won a silver medal in the 1966 British Empire and Commonwealth Games 4 x 440 yards relay with Don Domansky, Ross MacKenzie and Bill Crothers.
</item 16>

<item 17>
Terry Baker
Terry Wayne Baker (born May 5, 1941) is a former American football and basketball player.

 He played college football and college basketball at the Oregon State University.

 He played as a quarterback for the Oregon State Beavers football team from 1960 to 1962, winning the Heisman Trophy as senior.

 In the spring of his senior year, he played in the Final Four of the 1963 NCAA Men's Division I Basketball Tournament with the Oregon State Beavers men's
basketball team.

 To date, he is the only athlete to win a Heisman Trophy and play in the Final Four.

 Baker was the first overall pick in the 1963 NFL draft and played with the Los Angeles Rams of the National Football League (NFL) from 1963 to 1965.

 He then played for one season in the Canadian Football League (CFL) with the Edmonton Eskimos, in 1966.

 Baker was inducted into the College Football Hall of Fame in 1982.
</item 17>

<item 18>
Tudor's Biscuit World
Tudor's Biscuit World is a restaurant chain based in Huntington, West Virginia, most commonly found in West Virginia.

 Many West Virginia locations share a building with Gino's Pizza and Spaghetti, although the chain is more extensive than Gino's (which is exclusive to West
Virginia), having locations in southern Ohio, eastern Kentucky, and southwestern Virginia.

 In 2016 a franchise was opened in Panama City, Florida.

 Tudor's serves biscuits, biscuit sandwiches, homestyle breakfasts and dinners, muffins, and several side dishes.

 The chain was originally based in Charleston, West Virginia and many of the biscuit sandwiches are named for sports teams of interest in that area, including
teams at Marshall University, West Virginia University, and The University of Charleston.
</item 18>

<item 19>
Santa Barbara International Marathon
The Santa Barbara International Marathon and Half Marathon is an annual race that takes place in Goleta, California and Santa Barbara, California.

 The inaugural race was on December 6, 2009.

 For the last five years the Santa Barbara City College has been the official host for the finish line and general operations.

 Rusty and June Snow are the co-directors of the race with Dan Campbell as the technical director.

 The Snow's moved from the East Coast and wanted to bring a marathon to Santa Barbara.

 After a few years of getting the race approved and organized it was finally set to happen in 2009, Rusty Snow states, “I learned to be stubborn from running
marathons.”

 The Santa Barbara International Marathon course serves as a Boston Marathon qualifier.
</item 19>

<item 20>
Michael Breed
Michael S. Breed (born May 14, 1962, in Greenwich, Connecticut) is a professional golf instructor and television host.

 In 2003, he was selected as a Top 100 Instructor in America by "Golf Magazine", in 2011, he was voted one of the Top 50 Instructors in America by Golf Digest
(now 13th on this list, and #1 in the state of New York.)

, in 2012, Breed was chosen as the PGA's National Teacher of the Year.

 Prior to his time as a television host, Breed was the Head Golf Professional at Sunningdale Country Club for 12 years from 2001–2012, and the Head Golf
Professional at Birchwood Country Club, as well as the Assistant Professional at Deepdale Golf Club and Augusta National Golf Club.

 He has served on different boards for the Metropolitan PGA for over 10 years and has represented the PGA of America at the National Golf Day in Washington D.C.
since 2012.

 He is involved in charities such as The First Tee, Folds of Honor, Hope for the Warriors, Wounded Warriors Foundation and Salute Military Golf Association.
</item 20>
=== END ITEM id=e18537a308ec7785 ===

=== ITEM id=0da770bef3bb93c8 ===
Gold sentences and facts:
Sentence 0: Henderson Point is a census-designated place (CDP) in Harrison County, Mississippi, United States.
  Fact 0.0: Henderson Point is a census-designated place (CDP).
  Fact 0.1: Henderson Point is in Harrison County, Mississippi, United States.
Sentence 1:  Along with the adjoining city of Gulfport, Biloxi is a county seat of Harrison County.
  Fact 1.0: Gulfport is a city adjoining Biloxi.
  Fact 1.1: Biloxi is a county seat of Harrison County.

Retrieved items:
<item 1>
Henderson County, Kentucky
Henderson County is a county located in the U.S. state of Kentucky.

 As of the 2010 census, the population was 46,250.

 The county seat is Henderson.

 The county was formed in 1798 and named for Colonel Richard Henderson who purchased 17,000,000 acre of land from the Cherokee Indians, part of which would
eventually make up the county.
</item 1>

<item 2>
Oldham County, Kentucky
Oldham County is a county located in the commonwealth of Kentucky.

 As of the 2010 census, the population was 60,316.

 Its county seat is La Grange.

 The county is named for Colonel William Oldham.

 Oldham County was a prohibition or completely dry county until January 2005 as the result of a 2004 'moist' vote, permitting sales of alcohol in restaurants
that seat at least 100 patrons in which 70%+ of total revenue is derived from sales of food.

 After a vote in late 2015; Oldham county has become a completely wet county.
</item 2>

<item 3>
Gwendolyn Elaine Armstrong
Gwendolyn Elaine Armstrong was a black Mississippi pioneer in the Civil Rights Movement.

 In September, 1965, she and Raylawni Branch, both local natives, integrated the University of Southern Mississippi at Hattiesburg.

 They thus completed the process of breaking the segregation barriers at Mississippi’s universities which had been begun by Clyde Kennard at (then) Mississippi
Southern College (1956–61) and carried forward by James Meredith at the University of Mississippi (September, 1962) and Richard Holmes at Mississippi State
University (July, 1965).
</item 3>

<item 4>
Piney Woods Country Life School
The Piney Woods Country Life School (or The Piney Woods School) is a co-educational independent historically African-American boarding school for grades 9-12 in
Piney Woods, unincorporated Rankin County, Mississippi.

 It is 21 mi south of Jackson.

 It is one of four remaining historically African-American boarding schools in the United States.

 It is currently the largest African-American boarding school, as well as being the second oldest continually operating African-American boarding school.
</item 4>

<item 5>
Ellendale, Delaware
Ellendale is a town in Sussex County, Delaware, United States.

 The population was 381 at the 2010 census, an increase of 16.5% since 2000.

 It is part of the Salisbury, Maryland-Delaware Metropolitan Statistical Area.

 Ellendale is the "Gateway to Delaware's Resort Beaches" because it is the town located on U.S. Highway 113, the resort area's westernmost border, and Delaware
Route 16, the resort area's northernmost border with the eastern border being the Delaware Bay and Atlantic Ocean and the southern border being the state line
with Maryland.

 Ellendale is home to the Philadelphia Bible College and the Harbor Christian Academy.
</item 5>

<item 6>
Jasper County Community Unit School District 1
Jasper County Community Unit School District 1 is a unified school district based in Jasper County's county seat of Newton, Illinois; it is the only school
district in the county and is, consequently, the main educational body in all of Jasper County, although it serves portions of Effingham County and Cumberland
County as well.

 This school district is composed of six schools in total; four elementary schools, one junior high school, and one high school.

 There is also a prekindergarten program run at the high school of the district should parents wish to enroll their children early.

 Willow Hill Elementary School, which is located in the village of its namesake, serves only kindergarteners; its proximity to the county seat and central
position in the county allows its students to dawn from all parts of the county and still have easy access to the elementary school they will attend.

 The principal of Willow Hill is Dave Parker.

 Grove Elementary School is located in Island Grove, Illinois, the highest point of elevation in the county.

 Grove Elementary School educates students from kindergarten to grade six, and it runs a prekindergarten program as well.

 Craig Carr is the principal of this school.
</item 6>

<item 7>
McIntosh County Seat War
The McIntosh County Seat War was a dispute in Oklahoma over the location of the McIntosh County seat that took place between 1907 and 1909.

 Following a pair of elections that resulted in the town of Checotah being designated as the new county seat, the people of Eufaula refused to hand over the
county records.

 As a result, a group of heavily armed men from Chectotah attempted to seize the records, but were forced to surrender during the gunbattle that ensued.

 One year later, after another close election, Eufaula became the permanent county seat.
</item 7>

<item 8>
Hendersonville, North Carolina
Hendersonville is a city in Henderson County, North Carolina United States.

 This city is 22 miles south of Asheville.

 It is the county seat of Henderson County.

 Like the county, the city is named for 19th-century North Carolina Supreme Court Chief Justice Leonard Henderson.
</item 8>

<item 9>
Oldham County, KY (2010: 60,316; seat La Grange), named for William Oldham, became fully wet in 2015 after limited restaurant sales began in 2005. Casey County
(15,955; Liberty), formed 1806, is dry, Appalachian, wholly in the Knobs, and hosts an Apple Festival. Virginia’s Kentucky County (1776–c.1780) had its seat at
Harrodstown. Piney Woods School,
</item 9>

<item 10>
Nashville Terminal Subdivision
The Nashville Terminal Subdivision is a railroad line owned by CSX Transportation in the U.S. State of Tennessee.

 The Subdivision is broken up into 5 sections all in Nashville, Tennessee.

 The northern part of the Terminal is in Madison, Tennessee at milepost 000/0BA 174 on the southern end of the Ex-L&N Mainline Subdivision at Monfort.

 Disptach for the Mainline Sub is known as "LD" which is part of the Cincinnati Division.

 From here in Madison begins the double track that stays for another 22 miles south to Brentwood, Tennessee.

 At milepost 000/0BA/00H 176.6, the famous Johnny Cash "Amqui" location where the Ex-L&N Evansville, Indiana line, the Henderson Subdivision meets with the
Terminal.

 Dispatch for the Henderson Sub is known as "SA" and operates on AAR58.

 There are two crossings near each other, Williams Ave and Nesbitt Lane at Amqui.
</item 10>

<item 11>
Harbour Town Golf Links
Harbour Town Golf Links is a public golf course located in Sea Pines Plantation on Hilton Head Island in Beaufort County, South Carolina.

 Harbour Town Golf Links hosts the RBC Heritage, a PGA Tour event held in mid-April, usually the week after The Masters.

 Harbour Town Golf Links is ranked high among golf courses in America by "Golf Digest" and "Golf Magazine".

 The course consists of narrow fairways, overhanging oaks, pines, palmettos, and dark lagoons.

 Harbour Town Golf Links along with the Ocean Course and Heron Point, make up the Sea Pines Resort.
</item 11>

<item 12>
Henderson, Texas
Henderson is a city in Rusk County, northeast Texas, United States.

 The population was 13,712 at the 2010 census.

 It is the county seat of Rusk County.

 Henderson is named for James Pinckney Henderson, the first governor of Texas.
</item 12>

<item 13>
Jasper County Community Unit School District 1
Craig Carr is the principal of this school.

 Ste. Marie Elementary School is located in the southern Jasper County village of Ste. Marie, and serves students in grades one through six.

 The principal of Ste. Marie is David Parker, the principal of Willow Hill Elementary School.

 Newton Elementary School is located in the county seat of Newton, and serves most of west Jasper County's first through sixth graders under principal Travis
Wyatt.

 The latter three elementary schools feed into Jasper County Junior High School and are taught in the facility during seventh and eighth grade while being
supervised by Newton Elementary School principal Travis Wyatt before graduating into Newton Community High School.

 Students in grades nine through twelve spend their last leg of precollegiate education at this school; their principal is Ruth Kerner.

 The district superintendent is Ron Alburtus, and the district's mascot is the eagle.
</item 13>

<item 14>
Biloxi, Mississippi
Biloxi ( ) is a city in Harrison County, Mississippi, United States.

 The 2010 United States Census recorded the population as 44,054, and in 2016 the estimated population was 45,975.

 Along with the adjoining city of Gulfport, Biloxi is a county seat of Harrison County.
</item 14>

<item 15>
Pensacola International Airport
Pensacola International Airport (IATA: PNS, ICAO: KPNS, FAA LID: PNS) , formerly Pensacola Gulf Coast Regional Airport and Pensacola Regional Airport (Hagler
Field), is a public use airport three nautical miles (6 km) northeast of the central business district of Pensacola, in Escambia County, Florida, United States.

 It is owned by the City of Pensacola.

 Despite the name, this airport does not offer direct international flights.

 This airport is one of the five major airports in North Florida, others being: Northwest Florida Beaches International Airport, Destin-Fort Walton Beach
Airport Tallahassee International Airport, and Jacksonville International Airport.
</item 15>

<item 16>
Great Neck, NY, encompasses nine North Hempstead villages/hamlets (~40,000 residents), five ZIP codes and one school district; Saddle Rock is its Blue Ribbon
K–5 school. Floral Park village had 15,863 residents in 2010. Old Country Road serves central Nassau shopping and partly borders Hempstead/North Hempstead. Long
Island’s 75-mile outer barrier separates lagoons from the Atlantic. The Nassau Herald serves Five Towns. Other entries describe
</item 16>

<item 17>
H-T Ranch
H-T Ranch is a historic ranch complex 10 mi west of Amidon, North Dakota.

 The ranch originally consisted of ten buildings; however, only the ranch house and log barn survive.

 The ranch served as the headquarters of the Little Missouri Cattle Company, which was run by Arthur Clark Hidekoper.

 Hidekober established the ranch in the 1880s, and by the end of the decade, it had become the "most notable" ranch in the area.

 The ranch house, called Shackford, was built in 1896; its uncommon style resembles a bungalow but also borrows from other styles such as the Stick style.

 By 1906, the "Fargo Forum" described the ranch as "the biggest and most important [ranch] in the state" and "one of the largest horse raising outlets in the
world".

 In the same year, Hidekoper sold the 70,000 acre ranch; the sale was the largest land deal in North Dakota history.

 After the sale, a land company reduced the ranch to 5000 acre ; it was later used as a dude ranch in the 1920s.
</item 17>

<item 18>
Raeford, North Carolina
Raeford is a city in Hoke County, North Carolina, United States.

 The population was 4,626 at the 2010 census.

 It is the county seat of Hoke County.

 The county was named after Confederate General Robert F. Hoke, a North Carolina native.
</item 18>

<item 19>
Paulding, Mississippi
Paulding is an unincorporated community in and one of the two county seats of Jasper County, Mississippi.

 It is the only unincorporated county seat in Mississippi.

 Settled in 1833, it was named by United States settlers in honor of Revolutionary War hero John Paulding.

 After its citizens refused to contribute to a new railroad, the community was bypassed in favor of Bay Springs, Mississippi, which was designated a railroad
stop to the west and the second county seat.

 It attracted more development and industry.
</item 19>

<item 20>
Henderson Point, Mississippi
Henderson Point is a census-designated place (CDP) in Harrison County, Mississippi, United States.

 It is part of the Gulfport–Biloxi Metropolitan Statistical Area.

 The population was 170 at the 2010 census.
</item 20>
=== END ITEM id=0da770bef3bb93c8 ===

=== ITEM id=38af9758d2b521b5 ===
Gold sentences and facts:
Sentence 0:  One of only three writers to win the Pulitzer Prize for Fiction more than once (the others were Booth Tarkington and William Faulkner), Updike published more than twenty novels, more than a dozen short-story collections, as well as poetry, art and literary criticism and children's books during his career.
  Fact 0.0: Updike was one of only three writers to win the Pulitzer Prize for Fiction more than once.
  Fact 0.1: The other two writers who won the Pulitzer Prize for Fiction more than once were Booth Tarkington and William Faulkner.
  Fact 0.2: Updike published more than twenty novels during his career.
  Fact 0.3: Updike published more than a dozen short-story collections during his career.
  Fact 0.4: Updike published poetry during his career.
  Fact 0.5: Updike published art and literary criticism during his career.
  Fact 0.6: Updike published children's books during his career.
Sentence 1:  Seventeen of his novels were bestsellers, and more than 100 million copies of his books are in print.
  Fact 1.0: Seventeen of Updike's novels were bestsellers.
  Fact 1.1: More than 100 million copies of Updike's books are in print.

Retrieved items:
<item 1>
David Ignatius
David R. Ignatius (May 26, 1950), is an American journalist and novelist.

 He is an associate editor and columnist for "The Washington Post".

 He also co-hosts PostGlobal, an online discussion of international issues at Washingtonpost.com, with Fareed Zakaria.

 He has written nine novels, including "Body of Lies", which director Ridley Scott adapted into a film.

 He is a former Adjunct Lecturer at the Kennedy School of Government at Harvard University and currently Senior Fellow to the Future of Diplomacy Program.

 He has received numerous honors, including the Legion of Honor from the French Republic, the Urbino World Press Award from the Italian Republic, and a lifetime
achievement award from the International Committee for Foreign Journalism.
</item 1>

<item 2>
*The 39 Clues: Doublecross*, the series’ fourth installment, follows a divided Cahill family. Ian Kabra’s leadership is challenged by a coup led by the Outcast,
who forces the family to avert historical disasters; revelations include Grace’s cruelty and the Outcast’s identity as Nathaniel Hartford.

*Net Force Explorers* is a Tom Clancy–Steve Pieczenik young-adult spin-off; titles listed include *Deathworld*, *Safe House*,
</item 2>

<item 3>
Orson Scott Card (b. 1951), an American novelist and commentator, is best known for the Ender series. *Ender’s Game* (1985) and *Speaker for the Dead* (1986)
won Hugo and Nebula Awards in consecutive years. Related works include *Ender in Exile* (2008), *A War of Gifts* (2007), and *Shadow of the Hegemon* (2001); the
1977 “Ender
</item 3>

<item 4>
Tom Clancy's Net Force Explorers: Duel Identity
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 4>

<item 5>
Tom Clancy's Net Force Explorers: Gameprey
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 5>

<item 6>
Nelson DeMille
Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.

 His novels include "Plum Island", "The Charm School", and "The Gold Coast".

 DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
</item 6>

<item 7>
The entries profile writers, artists, scholars, and public figures across literature, journalism, film, and politics. Highlights include Thomas Merton, the
Catholic monk and writer honored by a peace award and studied by an international society; W. Somerset Maugham, whose namesake prize supports young writers’
travel; and notable authors such as Mencken, Orwell, Updike, Malamud, Chatwin, and Gass. Other topics include literary awards, bibliographies, influential
editors, Camb
</item 7>

<item 8>
Nelson Algren (1909–1981), an American writer, published *The Man with the Golden Arm* in 1949; it won the 1950 National Book Award and was adapted into a 1955
film. His 1956 novel *A Walk on the Wild Side* is known for his three rules of life: avoid cards with “Doc,” food at “Mom’s,” and partners with worse troubles
than yours.

Nelson DeMille (born 1943
</item 8>

<item 9>
Tom Clancy
Thomas Leo "Tom" Clancy Jr. (April 12, 1947 – October 1, 2013) was an American novelist best known for his technically detailed espionage and military-science
story lines set during and after the Cold War.

 Seventeen of his novels were bestsellers, and more than 100 million copies of his books are in print.

 His name was also used on movie scripts written by ghost writers, nonfiction books on military subjects, and video games.

 He was a part-owner of the Baltimore Orioles and vice-chairman of their community activities and public affairs committees.
</item 9>

<item 10>
Tom Clancy's Rainbow 6: Patriots
Tom Clancy's Rainbow 6: Patriots is a cancelled first-person shooter video game, part of the "Tom Clancy's Rainbow Six" series, announced on the cover of the
December 2011 issue of "Game Informer".

 It was to be published by Ubisoft, and was developed by the company's Montreal studio, with additional development by Ubisoft Toronto and Red Storm
Entertainment.

 Due to the death of Tom Clancy in October 2013, concern was raised that this game would become the last to bear his name.

 Ubisoft has since stated that they will continue putting Tom Clancy's name on future Tom Clancy titles out of respect for the late author.
</item 10>

<item 11>
Kate Atkinson’s 2015 *A God in Ruins*, companion to *Life After Life*, follows Teddy Todd in WWII and won the Costa Novel Award. Other works include John
Howard’s Central/Eastern European fiction; Conrad’s *Heart of Darkness*, Marlow’s Congo voyage and Kurtz obsession; Keri Hulme’s Booker-winning *The Bone
People*; Karen Joy Fowler’s PEN/Faulkner-winning, Booker-shortlisted *We Are All Completely Beside Ours
</item 11>

<item 12>
John Updike
John Hoyer Updike (March 18, 1932 – January 27, 2009) was an American novelist, poet, short story writer, art critic, and literary critic.

 One of only three writers to win the Pulitzer Prize for Fiction more than once (the others were Booth Tarkington and William Faulkner), Updike published more
than twenty novels, more than a dozen short-story collections, as well as poetry, art and literary criticism and children's books during his career.
</item 12>

<item 13>
Tom Clancy's Net Force Explorers: Deathworld
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 13>

<item 14>
Joel Snape
Joel Snape (born 28 February 1979) is an English author.

 He is most famous for having written the Dylan Douglas series, described by the Daily Telegraph as having the "flavour of a junior Martin Amis."

 He is also GMA-nominated contributor to the UK's Official PlayStation Magazine and unofficial PlayStation magazine PSM3, has written for Venue, and previously
worked as The Boy Next Door, an agony uncle for J-17.

 He was the second person in the world to buy a PlayStation 3 commercially, and is currently the editor at large of the UK edition of Men's Fitness magazine.
</item 14>

<item 15>
Stephen R. Donaldson
Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant",
his ten-novel fantasy series.

 His work is characterized by psychological complexity, conceptual abstractness, moral bleakness, and the use of an arcane vocabulary, and has attracted
critical praise for its "imagination, vivid characterizations, and fast pace".

 He earned his bachelor's degree from The College of Wooster and a Master's degree from Kent State University.

 He currently resides in New Mexico.
</item 15>

<item 16>
Tom Clancy's Net Force Explorers: High Wire
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 16>

<item 17>
Joe McGinniss
Joseph R. McGinniss, Sr. (December 9, 1942 – March 10, 2014), known as Joe McGinniss, was an American non-fiction writer and novelist.

 The author of twelve books, he first came to prominence with the best-selling "The Selling of the President 1968" which described the marketing of
then-presidential candidate Richard Nixon.

 He is popularly known for his trilogy of bestselling true crime books — "Fatal Vision", "Blind Faith" and "Cruel Doubt" — which were adapted into TV miniseries
in the 1980s and 90s.

 His last book was "The Rogue: Searching for the Real Sarah Palin", an account of Sarah Palin, the former governor of Alaska who was the 2008 Republican
vice-presidential nominee.
</item 17>

<item 18>
Tom Clancy's Net Force Explorers: Death Match
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 18>

<item 19>
Michael Cunningham
Michael Cunningham (born November 6, 1952) is a U.S. novelist and screenwriter.

 He is best known for his 1998 novel "The Hours", which won the Pulitzer Prize for Fiction and the PEN/Faulkner Award in 1999.

 Cunningham is a senior lecturer of creative writing at Yale University.
</item 19>

<item 20>
Tom Clancy's Net Force Explorers: Safe House
Tom Clancy's Net Force Explorers or Net Force Explorers is a series of young adult novels created by Tom Clancy and Steve Pieczenik as a spin-off of the
military fiction series Tom Clancy's Net Force.
</item 20>
=== END ITEM id=38af9758d2b521b5 ===

=== ITEM id=d23a8a3cc7442681 ===
Gold sentences and facts:
Sentence 0: Principal photography started April 26 , 1965 , at the 20th Century - Fox Studios and 20th Century - Fox Ranch , California . Other filming locations , simulating the desert , were Buttercup Valley , Arizona and Pilot Knob Mesa , California . The flying sequences were all filmed at Pilot Knob Mesa near Winterhaven , located in California 's Imperial Valley , on the western fringes of Yuma , Arizona .
  Fact 0.0: Principal photography started on April 26, 1965.
  Fact 0.1: Principal photography started at the 20th Century-Fox Studios in California.
  Fact 0.2: Principal photography started at the 20th Century-Fox Ranch in California.
  Fact 0.3: Other filming locations, which simulated the desert, were Buttercup Valley in Arizona.
  Fact 0.4: Other filming locations, which simulated the desert, were Pilot Knob Mesa in California.
  Fact 0.5: The flying sequences were all filmed at Pilot Knob Mesa.
  Fact 0.6: Pilot Knob Mesa is near Winterhaven.
  Fact 0.7: Pilot Knob Mesa is located in California's Imperial Valley.
  Fact 0.8: Pilot Knob Mesa is on the western fringes of Yuma, Arizona.

Retrieved items:
<item 1>
The Flight of the Phoenix (1965 film)
.. Hush , Sweet Charlotte ( 1964 ) The Flight of the Phoenix ( 1965 ) The Dirty Dozen ( 1967 ) The Legend of Lylah Clare ( 1968 ) The Killing of Sister George (
1968 ) Too Late the Hero ( 1970 ) The Grissom Gang ( 1971 ) Ulzana 's Raid ( 1972 ) Emperor of the North Pole ( 1973 ) The Longest Yard ( 1974 ) Hustle ( 1975 )
Twilight 's Last Gleaming ( 1977 ) The Choirboys ( 1977 ) The Frisco Kid ( 1979 ) ... All the Marbles ( 1981 ) Retrieved from ``
https://en.wikipedia.org/w/index.
</item 1>

<item 2>
The Flight of the Phoenix (1965 film)
The Making of the Great Aviation Films . General Aviation Series , Volume 2 , 1989 . Jones , Ken D. , Arthur F. McClure and Alfred E. Twomey . The Films of
James Stewart . New York : Castle Books , 1970 . Munn , Michael . Jimmy Stewart : The Truth Behind The Legend . Fort Lee , New Jersey : Barricade Books Inc. ,
2006 . ISBN 1 - 56980 - 310 - 2 . Pickard , Roy . Jimmy Stewart : A Life in Film . New York : St. Martin 's Press , 1992 . ISBN 0 - 312 - 08828 - 0 . Robbins ,
Jhan . Everybody 's Man : A Biography of Jimmy Stewart . New York : G.P. Putnam 's Sons , 1985 . ISBN 0 - 399 - 12973 - 1 . Thomas , Tony . A Wonderful Life :
The Films and Career of James Stewart . Secaucus , New Jersey : Citadel Press , 1988 .
</item 2>

<item 3>
The Flight of the Phoenix (1965 film)
The flying sequences were all filmed at Pilot Knob Mesa near Winterhaven , located in California 's Imperial Valley , on the western fringes of Yuma , Arizona .
Aircraft used ( edit ) The Phoenix `` static '' model as seen in the film In 2005 , Hollywood aviation historian Simon Beck identified the aircraft used in the
film : Fairchild C - 82A Packet , N6887C -- flying shots . Fairchild C - 82A Packet , N4833V -- outdoor location wreck . Fairchild C - 82A Packet , N53228 --
indoor studio wreck . Fairchild R4Q - 1 Flying Boxcar ( the USMC C - 119C variant ) , BuNo. 126580 -- non-flying Phoenix prop . Tallmantz Phoenix P - 1 , N93082
-- flying Phoenix aircraft . North American O - 47 A , N4725V -- second flying Phoenix . The C - 82As were from Steward - Davies Inc. at Long Beach , California
, while the O - 47A came from the Planes of Fame air museum in California .
</item 3>

<item 4>
The Flight of the Phoenix (1965 film)
Whatever Happened to Robert Aldrich ? : His Life and Films ( 1st ed . ) . New York : Limelight Ed . p. 267 . ISBN 9780879101855 . Jump up ^ `` Box office Robert
ALDRICH '' . Box Office Story . 2013 - 05 - 27 . Retrieved 2017 - 01 - 18 . Jump up ^ `` The Flight of the Phoenix '' . Turner Classic Movies . Retrieved
February 29 , 2016 . Jump up ^ `` Final Flight - ' Phoenix ' '' . Check-six.com . Retrieved 2017 - 01 - 18 . Jump up ^ Crowther , Bosley ( 1966 - 02 - 01 ) . ``
Movie Review -- Screen : From the Ashes : ' Flight of the Phoenix ' on View at 2 Theaters '' . The New York Times ( nytimes.com ) . Retrieved 2018 - 01 - 19 .
Jump up ^ Variety staff ( 1964 ) .
</item 4>

<item 5>
The Flight of the Phoenix (1965 film)
The R4Q - 1 was purchased from Allied Aircraft of Phoenix , Arizona . The aerial camera platform was a B - 25J Mitchell , N1042B , which was also used in the
1970 film Catch - 22 . The flying sequences were flown by Paul Mantz , co-owner of the Tallmantz Aviation , filling in for his partner Frank Tallman , who had
injured his leg . A famous racing / stunt / movie pilot and collector of warplanes , Paul Mantz was flying the Tallmantz Phoenix P - 1 , the machine that was ``
made of the wreckage '' , in front of the cameras on the morning of July 8 , 1965 . He was performing touch - and - go landings , and on one touchdown the
fuselage buckled . The movie model broke apart and cartwheeled , killing Mantz and seriously injuring stuntman Bobby Rose on board .
</item 5>

<item 6>
The Flight of the Phoenix (1965 film)
( January 2017 ) ( Learn how and when to remove this template message ) The Flight of the Phoenix 1965 theatrical release poster Directed by Robert Aldrich
Produced by Robert Aldrich Written by Lukas Heller Based on The Flight of the Phoenix by Elleston Trevor Starring James Stewart Richard Attenborough Hardy
Krüger Peter Finch Ernest Borgnine Ian Bannen Music by Frank De Vol Cinematography Joseph Biroc Edited by Michael Luciano Production company The Associates and
Aldrich Distributed by 20th Century Fox Release date December 15 , 1965 ( 1965 - 12 - 15 ) Running time 142 minutes Country United States Language English
Budget $5,355,000 or $3.8 million Box office $3 million ( US / Canada rentals ) 311,136 admissions ( France ) The Flight of the Phoenix is a 1965 American drama
film starring James Stewart , produced and directed by Robert Aldrich , and based on the 1964 novel The Flight of the Phoenix by Elleston Trevor .
</item 6>

<item 7>
The Flight of the Phoenix (1965 film)
Jump up ^ Variety staff ( 1964 ) . Flight of the Phoenix , film review , Variety , December 31 , 1964 . Retrieved 2018 - 01 - 19 . Jump up ^ The Academy of
Motion Picture Arts and Sciences . `` The 38th Academy Awards , 1966 '' , honoring the films of 1965 ; awards presented at Santa Monica Civic Auditorium , Santa
Monica , California , April 18 , 1966 . Retrieved 2018 - 01 - 19 . Further reading ( edit ) Cox , Stephen . It 's a Wonderful Life : A Memory Book . Nashville ,
Tennessee : Cumberland House , 2003 . ISBN 1 - 58182 - 337 - 1 . Eliot , Mark . Jimmy Stewart : A Biography . New York : Random House , 2006 . ISBN 1 - 4000 -
5221 - 1 . Hardwick , Jack and Ed Schnepf . `` A Viewer 's Guide to Aviation Movies . '' The Making of the Great Aviation Films .
</item 7>

<item 8>
The Flight of the Phoenix (1965 film)
at 08 : 30 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 8>

<item 9>
The Flight of the Phoenix (1965 film)
Dorfmann claims that the principles are exactly the same , and that in many aspects models require much more exacting designs and can be less forgiving than
full - size aircraft , but Towns and Moran are horrified at the idea of flying a plane made by a man who works with `` toys '' . Without any other choice ,
however , they decide to forge ahead with the plan . Just as the water supplies are exhausted , the Phoenix is completed . Only seven starter cartridges are
available for the engine , and the first four startup attempts are unsuccessful . Towns decides to fire the fifth cartridge with the ignition off , to clear the
engine 's cylinders , which he does over Dorfmann 's strenuous objection . The next startup is successful . The men pull the Phoenix to a nearby hilltop and
climb onto the wings . When Towns guns the engine , the Phoenix slides down the hill and along a lake bed before taking off . After landing at an oasis with a
manned oil rig , the men celebrate and Towns and Dorfmann are reconciled . Cast ( edit ) James Stewart as Capt .
</item 9>

<item 10>
The Flight of the Phoenix (1965 film)
Secaucus , New Jersey : Citadel Press , 1988 . ISBN 0 - 8065 - 1081 - 1 . External links ( edit ) The Flight of the Phoenix ( 1965 ) on IMDb The Flight of the
Phoenix at Rotten Tomatoes The Flight of the Phoenix at AllMovie The Jimmy Stewart Museum Home Page The Flight of the Phoenix at the TCM Movie Database The
Flight of the Phoenix at the American Film Institute Catalog ( hide ) Films directed by Robert Aldrich Big Leaguer ( 1953 ) World for Ransom ( 1954 ) Apache (
1954 ) Vera Cruz ( 1954 ) Kiss Me Deadly ( 1955 ) The Big Knife ( 1955 ) Autumn Leaves ( 1956 ) Attack ( 1956 ) Ten Seconds to Hell ( 1959 ) The Angry Hills (
1959 ) The Last Sunset ( 1961 ) Sodom and Gomorrah ( 1962 ) What Ever Happened to Baby Jane ? ( 1962 ) 4 for Texas ( 1963 ) Hush ... Hush ,
</item 10>

<item 11>
The Flight of the Phoenix (1965 film)
The story describes a small group of men struggling to survive their aircraft 's emergency landing in the Sahara Desert , and stars Richard Attenborough , Peter
Finch , Hardy Krüger and Ernest Borgnine . The ensemble cast includes Ian Bannen , Ronald Fraser , Christian Marquand , Dan Duryea and George Kennedy as other
passengers on the aircraft . Though the film was a failure at the box office , it has since gained a large following . Contents ( hide ) 1 Plot 2 Cast 3
Production 3.1 Locations 3.2 Aircraft used 4 Reception 5 Awards 6 See also 7 References 8 Further reading 9 External links Plot ( edit ) Frank Towns ( James
Stewart ) is the pilot of a twin - engine Fairchild C - 82 Packet cargo plane flying from Jaghbub to Benghazi in Libya ; Lew Moran ( Richard Attenborough ) is
the navigator . The passengers include Capt . Harris ( Peter Finch ) and Sgt . Watson ( Ronald Fraser ) of the British Army ; Dr.
</item 11>

<item 12>
The Flight of the Phoenix (1965 film)
org/w/index.php?title=The_Flight_of_the_Phoenix_(1965_film)&oldid=832173551 '' Categories : English - language films 20th Century Fox films 1965 films 1960s
disaster films 1960s drama films American adventure drama films American aviation films American disaster films American films Films scored by Frank De Vol
Films about aviation accidents or incidents Films based on British novels Films directed by Robert Aldrich Films set in deserts Films set in Libya Films set on
airplanes Films shot in Arizona Films shot in California American survival films Hidden categories : Wikipedia spam cleanup from January 2017 Wikipedia further
reading cleanup Pages using div col with deprecated parameters Articles needing additional references from January 2017 All articles needing additional
references Talk Contents About Wikipedia Català Deutsch Español Euskara Français Italiano Lëtzebuergesch Bahasa Melayu Nederlands 日本 語 Norsk Plattdüütsch Polski
Português Русский Srpskohrvatski / српскохрватски Svenska 8 more Edit links This page was last edited on 24 March 2018 ,
</item 12>

<item 13>
Flight (Grey's Anatomy)
I 've done very little greenscreen work , but it 's just a pooper . I do n't care how much you blow that fan on my face , there 's not a helicopter coming at me
. It 's really hard to manufacture the clear reality of what that is , but when you are on a mountain and you are freezing , you 're freezing . '' -- Oh 's
impressions on shooting in the mountains The episode was written by Shonda Rhimes , and directed by Rob Corn . Featured music included The Paper Kites ' ``
Featherstone '' and Feist 's ' Graveyard `` . Filming took place in Big Bear Lake , California , a location previously used in the seventh season for Yang and
Shepherd 's fishing trip . Commenting on the filming conditions , Leigh said : `` It would rain and be sunny and hot . I never died before ( on camera ) . That
sounds funny saying that . I think everyone has an emotional wellspring and that happened to be a moment where I was sprung . Everybody was very accommodating
-- the crew , cast .
</item 13>

<item 14>
The Flight of the Phoenix (1965 film)
The Flight of the Phoenix ( 1965 film ) - wikipedia The Flight of the Phoenix ( 1965 film ) Jump to : navigation , search This article 's further reading may
not follow Wikipedia 's content policies or guidelines . Please improve this article by removing less relevant or redundant publications with the same point of
view ; or by incorporating the relevant publications into the body of the article through appropriate citations .
</item 14>

<item 15>
The Flight of the Phoenix (1965 film)
Cast ( edit ) James Stewart as Capt . Frank Towns Richard Attenborough as Lew Moran Hardy Krüger as Heinrich Dorfmann Peter Finch as Capt . Harris Ernest
Borgnine as Trucker Cobb Ian Bannen as `` Ratbags '' Crow Ronald Fraser as Sgt . Watson Christian Marquand as Dr. Renaud Dan Duryea as Standish George Kennedy
as Mike Bellamy Gabriele Tinti as Gabriel Alex Montoya as Carlos Peter Bravos as Tasso William Aldrich as Bill Barrie Chase as Farida Stanley Ralph Ross as Arab
singer ( voice ; uncredited ) Production ( edit ) This section needs additional citations for verification . Please help improve this article by adding
citations to reliable sources . Unsourced material may be challenged and removed . ( January 2017 ) ( Learn how and when to remove this template message )
Locations ( edit ) Principal photography started April 26 , 1965 , at the 20th Century - Fox Studios and 20th Century - Fox Ranch , California . Other filming
locations , simulating the desert , were Buttercup Valley , Arizona and Pilot Knob Mesa , California .
</item 15>

<item 16>
The Flight of the Phoenix (1965 film)
Although principal photography was completed on August 13 , 1965 , in order to complete filming , a North American O - 47 A ( N4725V ) from the Planes of Fame
Air Museum in Chino , California was modified and used as a flying Phoenix stand - in . With the canopy removed , a set of skids attached to the main landing
gear as well as ventral fin added to the tail , it sufficed as more - or-less a visual lookalike . Filming using the O - 47A was completed in October / November
1965 . It appears in the last flying scenes , painted to look like the earlier Phoenix P - 1 . The final production utilized a mix of footage that included the
O - 47A , the `` cobbled - together '' Phoenix and Phoenix P - 1 . The final credit on the screen was , `` It should be remembered ... that Paul Mantz , a fine
man and a brilliant flyer gave his life in the making of this film ... '' Reception ( edit ) The film opened in selected theaters on December 15 , 1965 , with a
full release in 1966 .
</item 16>

<item 17>
The Flight of the Phoenix (1965 film)
Harris and Carlos attempt to walk to an oasis . Carlos leaves his monkey behind with the men . Harris and Towns refuse to let Cobb go along , but Cobb defiantly
follows and dies . Days later , Harris returns to the crash site alone and barely alive . Meanwhile , Dorfmann has been working on a radical idea : He believes
they can build a new aircraft from the wreckage . The C - 82 has twin booms extending rearwards from each engine and connected by the horizontal stabilizer .
Dorfmann 's plan is to attach the outer sections of the both wings to the left engine and left boom , discarding the center fuselage and both inner wing
sections of the aircraft . The passengers will ride on top of the wings . Harris and Moran believe he is either joking or delusional . The argument is
complicated by a personality clash between Towns , a proud old traditionalist aviator , and Dorfmann , an equally proud young technician . Moran struggles to
keep the peace .
</item 17>

<item 18>
The Flight of the Phoenix (1965 film)
Moran struggles to keep the peace . Although Towns is resistant , Renaud points out that activity and any hope will keep the men 's morale up , and so Towns
agrees with the plan . Dorfmann supervises the reconstruction , while Towns remains doubtful . During the work , Gabriel commits suicide by slitting his wrist ,
making the men so depressed that they contemplate giving up the new plane 's construction . Dorfmann is caught exceeding his water ration , but explains that he
alone has been working continuously , and promises to not do it again while demanding they all work equally hard . Moran talks Towns into resuming work on the
aircraft . When the new aircraft is almost complete , Standish labels it `` The Phoenix '' after the mythical bird that is reborn from its ashes . Any good mood
, however , is quashed after a band of natives comes nearby . While the others ( and the aircraft ) remain hidden , Harris and Renaud go to ask them for help --
and are murdered . Additionally , Towns and Moran learn that Dorfmann designs model airplanes rather than full - sized ones .
</item 18>

<item 19>
The Flight of the Phoenix (1965 film)
Watson ( Ronald Fraser ) of the British Army ; Dr. Renaud ( Christian Marquand ) , a physician ; Heinrich Dorfmann ( Hardy Krüger ) , a German aeronautical
engineer ; and an oil company accountant named Standish ( Dan Duryea ) . There are also several oil workers , including Trucker Cobb ( Ernest Borgnine ) , a
mentally - disturbed foreman ; Ratbags Crow ( Ian Bannen ) , a mean - spirited , sardonic Scot ; Carlos ( Alex Montoya ) and his pet monkey ; and Gabriel (
Gabriele Tinti ) . A sudden sandstorm disables the engines , forcing Towns to crash - land in the desert . As the aircraft careens to a stop , several oil drums
and oil drilling tools break loose and severely injure Gabriel 's leg . Two other workers are killed . The radio is unusable , but the survivors are too far off
- course to be found and rescued . They have a large quantity of dates for food , but their water will last for only ten to fifteen days even if they avoid
physical exertion .
</item 19>

<item 20>
The Flight of the Phoenix (1965 film)
Bosley Crowther of the New York Times dismissed it as `` grim and implausible '' , while Variety praised the film as an `` often - fascinating and superlative
piece of filmmaking highlighted by standout performances and touches that show producer - director at his best . '' Awards ( edit ) The Flight of the Phoenix
was nominated for two Academy Awards : Ian Bannen for Supporting Actor and Michael Luciano for Film Editing . See also ( edit ) Flight of the Phoenix ( 2004
film ) , a re-make of this film Lady Be Good ( aircraft ) List of American films of 1965 List of film accidents Survival film , about the film genre , with a
list of related films Tragedy at Kufra References ( edit ) ^ Jump up to : Solomon , Aubrey ( 2002 ) . Twentieth Century Fox : A Corporate and Financial History
( 1st ed . ) . Lanham , Maryland : Scarecrow . ISBN 9780810842441 . Jump up ^ Silver , Alain ; Ursini , James ( 1995 ) . Whatever Happened to Robert Aldrich ?
</item 20>
=== END ITEM id=d23a8a3cc7442681 ===
