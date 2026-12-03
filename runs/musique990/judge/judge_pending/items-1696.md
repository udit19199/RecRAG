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

=== ITEM id=b9e5de9073c6b4fb ===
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
David Davis (U.S. politician)
David Lee Davis (born November 6, 1959) is a Republican politician from Tennessee and one-term member (2007–2009) of the United States House of Representatives
and Tennessee House of Representatives. He represented Tennessee's 1st congressional district, located in the northeastern portion of the state and centered on
the Tri-Cities area, but was defeated in the 2008 primary by Johnson City Mayor Phil Roe.
</item 1>

<item 2>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 2>

<item 3>
Vince Herman
Vince Herman is a guitarist and singer and songwriter best known for being one of the founding members of Leftover Salmon. Leftover Salmon started in 1989 as
somewhat of a melding of the Left Hand String Band and the Salmonheads, and became more and more popular over the sixteen years that followed. The band decided
to go their separate ways in 2005, but still play together (billed as Leftover Salmon) on occasion. Since the hiatus, Herman formed a new band named Great
American Taxi, who released their debut album in 2007. GAT toured extensively and garnered a following, with hijinx such as joining Peter Rowan on stage,
playing a Ficus tree for Moonalice. Often when finishing the first jam of the night he tells the crowd "I feel a hell of a lot more like I do now than I did a
few minutes ago". Vince toured with GAT until the Leftover Salmon tours called Vince away in 2013. Rumor has it you can find him playing in Oregon these days.
Great American Taxi is an ever evolving band with the likes of Todd Snider and Tim Carbone taking the stage since Vince's departure.
</item 3>

<item 4>
Gleason, Tennessee
Gleason is a town in Weakley County, Tennessee, United States. The population was 1,375 at the 2017 census. The city also holds the annual Tater Town Parade and
festival in the fall, and the Hometown Christmas event in the winter. The Ladies High School basketball team, the Lady Bulldogs, has won the State Championship
on three separate occasions, in 1992, 1999 and 2007.
</item 4>

<item 5>
Finley, Washington
Finley is a census-designated place (CDP) in Benton County, Washington, United States. The population was 6,012 at the 2010 census. It is located to the
southeast of the larger city of Kennewick.
</item 5>

<item 6>
Favre Lake (Nevada)
Favre Lake is a glacial tarn in the Ruby Mountains of Elko County, Nevada, United States. It is within the Ruby Mountains Wilderness, which is administered by
the Ruby Mountains Ranger District of the Humboldt-Toiyabe National Forest. The lake is located at the head of Kleckner Canyon, at approximately , and at an
elevation of 9511 feet (2899 m). It has an area of approximately 19 acres (7.7 hectares), and a depth of up to 45 feet (13.7 m). It is one of the sources of
Kleckner Creek, which after exiting the mountains merges with other streams to form the South Fork of the Humboldt River.
</item 6>

<item 7>
Alamo, Tennessee
Alamo is a town in Crockett County, Tennessee. Its population was 2,461 at the time of the 2010 U.S. Census. Alamo, for historical reasons, is the county seat
of Crockett County (see Davy Crockett and the Alamo). Alamo is located in the central part of West Tennessee, about 30 miles from the Mississippi River.
</item 7>

<item 8>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 8>

<item 9>
Baskin, Louisiana
Baskin is a village in Franklin Parish, Louisiana, United States. The population was 254 at the 2010 census, up from 188 in 2000. Baskin is located north of the
parish seat of Winnsboro.
</item 9>

<item 10>
Mesquite, Nevada
Mesquite is a U.S. city in Clark County, Nevada, adjacent to the Arizona state line and 80 miles (130 km) northeast of Las Vegas on Interstate 15. As of 2015,
the United States Census estimates that the city had a population of 17,496. The city is located in the Virgin River valley adjacent to the Virgin Mountains in
the northeastern part of the Mojave Desert. It is home to a growing retirement community, as well as several casino resorts and golf courses.
</item 10>

<item 11>
Tennessee
Tennessee is known as the "Volunteer State", a nickname some claimed was earned during the War of 1812 because of the prominent role played by volunteer
soldiers from Tennessee, especially during the Battle of New Orleans. Other sources differ on the origin of the state nickname; according to the Columbia
Encyclopedia, the name refers to volunteers for the Mexican–American War. This explanation is more likely, because President Polk's call for 2,600 nationwide
volunteers at the beginning of the Mexican-American War resulted in 30,000 volunteers from Tennessee alone, largely in response to the death of Davy Crockett
and appeals by former Tennessee Governor and now Texas politician, Sam Houston.
</item 11>

<item 12>
Arkansas Highway 242
Arkansas Highway 242 (AR 242, Hwy. 242) is an east–west state highway in Phillips County, Arkansas. The route of runs from Highway 44 near Helena-West Helena
north through the city and through the St. Francis National Forest to Highway 1 near Lexa. A segment of the route is part of the Mississippi River Trail,
essentially a bicycle-friendly version of the Great River Road.
</item 12>

<item 13>
Pleasant Hill, Nevada County, Arkansas
Pleasant Hill is an unincorporated community in Nevada County, Arkansas, United States. Pleasant Hill is located on Arkansas Highway 19, north-northwest of
Prescott.
</item 13>

<item 14>
Enos Bronson
Enos Bronson (March 31, 1774–April 22, 1823) was an American writer and newspaper publisher. A graduate of Yale College, he became the first head of the newly
founded Deerfield Academy.
</item 14>

<item 15>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 15>

<item 16>
Cumberland River
Although the Cumberland River basin is predominantly rural, there are also some large cities on the river, including Nashville and Clarksville, both in
Tennessee. In addition, the river system has been extensively developed for flood control, with major dams impounding both the main stem and many of its
important tributaries.
</item 16>

<item 17>
Lexington, Illinois
Lexington is a city in McLean County, Illinois, United States. The population was 2,060 at the 2010 census. There are two theories regarding the etymology of
the city name. One says it was named for the Battle of Lexington, where General Gridley's father fought. and the other that it was named for the home town of
James Brown, the town's co-founder.
</item 17>

<item 18>
Denny P. Hadley House
The Denny P. Hadley House is a property in Brentwood, Tennessee, United States, that dates from c.1840 and that was listed on the National Register of Historic
Places in 1988. It has also been known as Green Pastures and as Hadleywood.
</item 18>

<item 19>
Mount Wilkinson
Mount Wilkinson is a low mountain immediately north-northwest of and directly overlooking downtown Vinings, in southeast Cobb County, Georgia, USA. Although it
rises significantly from the surrounding terrain, it is actually at or slightly below the average elevation for the region, as it is in the Chattahoochee River
valley. Formerly called Signal Mountain, today it is commonly known as Vinings Mountain.
</item 19>

<item 20>
Middle Valley, Tennessee
Middle Valley is a census-designated place (CDP) in Hamilton County, Tennessee, United States. The population was 12,684 at the 2010 census. It is part of the
Chattanooga, TN–GA Metropolitan Statistical Area.
</item 20>

<item 21>
Where the Fast Lane Ends
Where the Fast Lane Ends is the 12th country studio album by the American country music group The Oak Ridge Boys, released via MCA Records in 1987. The album
features the singles "This Crazy Love" and "It Takes a Little Rain (To Make Love Grow)".
</item 21>

<item 22>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 22>

<item 23>
Farragut High School
Farragut High School, located at 11237 Kingston Pike, serves as a high school in Farragut, a suburb of Knoxville, Tennessee. Knox County Schools, the unified
Knox County, Tennessee school district, operates the school.
</item 23>

<item 24>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 24>

<item 25>
Vestal Goodman
Vestal Goodman died at the age 74 of complications from influenza while on Christmas vacation in Florida with her family. She died in the ambulance on the way
to the hospital in Celebration, Florida. Her son Rick said it was very appropriate for her death that it would happen in a place called Celebration.
</item 25>

<item 26>
Tennessee
In 2013 tourism within the state from local citizens accounted for 39.9% of tourists, the second highest originating location for tourists to Tennessee is the
state of Georgia, accounting for 8.4% of tourists.:17 Forty-four percent of stays in the state were "day trips", 25% stayed one night, 15% stayed two nights,
and 11% stayed 4 or more nights. The average stay was 2.16 nights, compared to 2.03 nights for the US as a whole.:40 The average person spent $118 per day: 29%
on transportation, 24% on food, 17% on accommodation, and 28% on shopping and entertainment.:44
</item 26>

<item 27>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 27>

<item 28>
Colonial Heights, Tennessee
Colonial Heights is a census-designated place (CDP) in Sullivan County, Tennessee, United States. The population was 6,934 at the 2010 census. It is part of the
Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area –
commonly known as the "Tri-Cities" region.
</item 28>

<item 29>
WGFX
WGFX is a radio station broadcasting on the FM band at 104.5 MHz licensed to the city of Gallatin, Tennessee, but serving the Nashville market as a whole. It is
currently branded as 104.5 The Zone, broadcasting a sports talk format. It is owned by Cumulus Media and operates out of studios in Nashville's Music Row
district. Its transmitter is located just north of downtown Nashville.
</item 29>

<item 30>
I Sang Dixie
"I Sang Dixie" is a song written and recorded by American country music artist Dwight Yoakam. It was released in October 1988 as the second single from his
album "Buenas Noches from a Lonely Room". In 1989, "I Sang Dixie" went to number one on the US Country chart.
</item 30>

<item 31>
James B. Simmons House
The James B. Simmons House, also known as the Simmons-Bond House, was built in 1903 by the noted Georgia architect E. Levi Prater for James B. Simmons, a
successful lumberman. The main occupants of the house have been the James B. Simmons and the Julius Belton Bond families. The property was add to the United
States National Register of Historic Places in 1983.
</item 31>

<item 32>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 32>

<item 33>
Nashville metropolitan area
The Mid-State Nashville - Davidson -- Murfreesboro -- Franklin, TN, Metropolitan Statistical Area Country United States State (s) Tennessee Largest city
Nashville Other cities Murfreesboro, Franklin Area Total 7,484 sq mi (19,380 km) Highest elevation 2,092 ft (638 m) Lowest elevation 359 ft (109 m) Population
(2016 est.) Total 1,865,298 Rank 36th in the U.S. Density 240 / sq mi (106 / km)
</item 33>

<item 34>
David, Kentucky
David is an unincorporated community and coal town in Floyd County, Kentucky, United States along County Route 404. Located in the Appalachian Mountains, it
lies approximately southeast of Lexington. The town was named for David L. Francis, president of Princess Elkhorn Coal Company which originally built and owned
the town. It bears the postal ZIP code 41616. The U.S. Census of 2000 recorded a population of 435.
</item 34>

<item 35>
Pleasant Hill, Saline County, Arkansas
Pleasant Hill is an unincorporated community in Saline County, Arkansas, United States. Pleasant Hill is north of Benton. The Pleasant Hill Methodist Church,
which is listed on the National Register of Historic Places, is located in Pleasant Hill. Pleasant Hill was established before the Civil War as an agricultural
community. The church has historically served as a community center and hosts a community reunion on the third Sunday of July each year.
</item 35>

<item 36>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 36>

<item 37>
Dan Fitzsimons
Dan Fitzsimons (born February 26, 1969) is an American screenwriter who has written a miniseries and two television movies. He co-wrote the miniseries
"Blackout" (2012) and wrote the TV movie "Desolation Canyon" (2006). He received the story credit for "Ring of Death" (2008) and was an associate producer for
the horror film "The Season" (2008) which was an official selection at Screamfest 2008. Raised in Janesville, Wisconsin, Fitzsimons attended Joseph A. Craig
High School.
</item 37>

<item 38>
Barnabas
Although the date, place, and circumstances of his death are historically unverifiable, Christian tradition holds that Barnabas was martyred at Salamis, Cyprus,
in 61 AD. He is traditionally identified as the founder of the Cypriot Orthodox Church. The feast day of Barnabas is celebrated on June 11.
</item 38>

<item 39>
Blumenthal, Texas
Blumenthal is an unincorporated farming and ranching community on the Pedernales River in Gillespie County, in the U.S. state of Texas. It is located halfway
between Fredericksburg and Stonewall on U.S. Highway 290, approximately at the intersection of Jung Lane. The community was believed to have been settled about
1900, and reached its peak population of twenty-five in 1945.
</item 39>

<item 40>
Glade Hill, Virginia
Glade Hill (also known as Gladehill) is an unincorporated community in Franklin County, Virginia, United States. Glade Hill is located on Virginia State Route
40 east of Rocky Mount. Glade Hill has a post office with ZIP code 24092, which opened on April 1, 1837.
</item 40>

<item 41>
Emmanuel Christian Seminary
Emmanuel Christian Seminary (formerly Emmanuel School of Religion) is the graduate theological seminary of Milligan College. The school is located near Johnson
City, Tennessee, United States in Elizabethton, Tennessee city limits and in the community of Milligan. The seminary was founded in 1965 as an freestanding
institution, though closely related to Milligan College, but became one of the graduate schools of the college in July 2015. It was founded by church leaders
and scholars within the Christian churches and churches of Christ and the Christian Church (Disciples of Christ) who recognized the need for a seminary rooted
in the heritage of the Stone-Campbell wing of the Reformed tradition while still engaging in theological preparation for ministers. The seminary's campus is
located on a hill overlooking the Appalachian Mountains of northeast Tennessee.
</item 41>

<item 42>
Capital punishment in the United States
As of November 2008, there is only one person on death row facing capital punishment who has not been convicted of murder. Demarcus Sears remains under a death
sentence in Georgia for the crime of "kidnapping with bodily injury." Sears was convicted in 1986 for the kidnapping and bodily injury of victim Gloria Ann
Wilbur. Wilbur was kidnapped and beaten in Georgia, raped in Tennessee, and murdered in Kentucky. Sears was never charged with the murder of Wilbur in Kentucky,
but was sentenced to death by a jury in Georgia for "kidnapping with bodily injury."
</item 42>

<item 43>
Woodchuck Lodge
Woodchuck Lodge, also known as John Burroughs Memorial State Historic Site is in Roxbury in the western Catskills of Delaware County, New York, was a summertime
home of naturalist John Burroughs. He is buried here, at the foot of a rock on which he played as a child. From the gravesite one has a panoramic view of
mountains.
</item 43>

<item 44>
Bouvier Beale
Beale was born on February 13, 1922, in New York City, New York. He was the youngest son of Phelan Beale Sr. and his wife Edith Ewing Bouvier Beale (known as
"Big Edie"), daughter of his father's law partner, John Vernou Bouvier Jr. Beale grew up at Grey Gardens at 3 West End Road in the wealthy Georgica Pond
neighborhood in East Hampton on Long Island. Beale was known as "Buddy" to his friends and family. He attended Westminster School in Simsbury, Connecticut.
</item 44>

<item 45>
Vytautas Bacevičius
Vytautas Bacevičius (born Vytautas Bacewicz in Łódź, Poland (then Russian Empire), 9 September 1905 – New York City, United States, 15 January 1970) was a
Lithuanian composer of radical and modernistic leanings. Most of his works are in an atonal idiom of his own devising. He developed a theory of 'cosmic music'
and came to regard Schoenberg's 12-note music as out-dated, regarding himself as a successor to Scriabin, André Jolivet and Varèse.
</item 45>

<item 46>
Capital punishment in the United States
The method of execution of federal prisoners for offenses under the Violent Crime Control and Law Enforcement Act of 1994 is that of the state in which the
conviction took place. If the state has no death penalty, the judge must choose a state with the death penalty for carrying out the execution. For offenses
under the Drug Kingpin Act of 1988, the method of execution is lethal injection. The Federal Correctional Complex in Terre Haute, Indiana is currently the home
of the only death chamber for federal death penalty recipients in the United States, where inmates are put to death by lethal injection. The complex has so far
been the only location used for federal executions post-Gregg. Timothy McVeigh and Juan Garza were put to death in June 2001, and Louis Jones, Jr. was put to
death on March 18, 2003.
</item 46>

<item 47>
Tennessee
Stretching west from the Blue Ridge for approximately 55 miles (89 km) is the Ridge and Valley region, in which numerous tributaries join to form the Tennessee
River in the Tennessee Valley. This area of Tennessee is covered by fertile valleys separated by wooded ridges, such as Bays Mountain and Clinch Mountain. The
western section of the Tennessee Valley, where the depressions become broader and the ridges become lower, is called the Great Valley. In this valley are
numerous towns and two of the region's three urban areas, Knoxville, the 3rd largest city in the state, and Chattanooga, the 4th largest city in the state. The
third urban area, the Tri-Cities, comprising Bristol, Johnson City, and Kingsport and their environs, is located to the northeast of Knoxville.
</item 47>

<item 48>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 48>

<item 49>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 49>

<item 50>
J. Stuart Wells House
J. Stuart Wells House, now the Ernest H. Parsons Funeral Home, is a historic home located at Binghamton in Broome County, New York, USA. It was built in
1867-1870 and designed by the noted New York State architect Isaac G. Perry. It is a -story brick dwelling on a cut stone foundation and topped by a hipped,
cross-gabled roof. It was expanded in the 1940s-1950s and features a wrap-around porch. Also on the property is a 2-story brick carriage house.
</item 50>

<item 51>
Swannanoa River
The Swannanoa River flows through the Swannanoa Valley of western North Carolina, and is a major tributary to the French Broad River. It begins at its
headwaters in Black Mountain, NC, however, it also has a major tributary near its headwaters: Flat Creek, which begins on the slopes of Mount Mitchell. The
Swannanoa River ends when it meets the French Broad at Biltmore Estate in Asheville. The river is 22 miles or 35 kilometers long, and it flows entirely within
the geographical boundaries of Buncombe County. It is a valuable resource to the county, providing drinking water to the Asheville metropolitan area, and
numerous recreational opportunities. In September 2004, massive rains from the remnants of Hurricane Frances and Hurricane Ivan caused the Swannanoa to flood,
causing major damage to the Biltmore Village section of Asheville, and to the other communities that it flows through.
</item 51>

<item 52>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 52>

<item 53>
Mount Olive, Bradley County, Arkansas
Mount Olive is an unincorporated community in Bradley County, Arkansas, United States. It is the location of (or is the nearest community to) Mt. Olive
Rosenwald School, which is located on Bradley Rd. 45 and is listed on the National Register of Historic Places.
</item 53>

<item 54>
Catlettsburg, Tennessee
Catlettsburg is an unincorporated community in Sevier County, Tennessee, United States. It is accessible via Tennessee Route 66 and Tennessee Secondary Primary
Route 338, north of downtown Sevierville.
</item 54>

<item 55>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 55>

<item 56>
Vatsvatnet
Vatsvatnet is a lake in the municipality of Vindafjord in Rogaland county, Norway. The lake lies south of the European route E134 highway and north of the
village of Vats. The long, narrow lake is long, and has a maximum width of . The primary outflow of the lake is the river Åmselva which flows south into the
Vatsfjorden.
</item 56>

<item 57>
Snoma Finnish Cemetery
The Snoma Finnish Cemetery is a cemetery located about 3.5 miles southeast of Fruitdale, in Butte County, South Dakota, United States. In 1885, a small Finnish
community called Snoma was founded nearby, and the residents built the cemetery. It was added to the National Register of Historical Places on November 13,
1985.
</item 57>

<item 58>
Ute Cemetery
Ute Cemetery, known as Evergreen Cemetery in the 19th century, is located on Ute Avenue in Aspen, Colorado, United States. It is a small, overgrown parcel with
approximately 200 burials. In 2002 it was listed on the National Register of Historic Places.
</item 58>

<item 59>
Velma Barfield
Velma Barfield was born in rural South Carolina, but was raised near Fayetteville, North Carolina. Barfield's father reportedly was physically abusive and her
mother, Lillian Bullard, did not intervene. She escaped by marrying Thomas Burke in 1949. The couple had two children and were reportedly happy until Barfield
had a hysterectomy and developed back pain. These events led to a behavioral change in Barfield and an eventual drug addiction.
</item 59>

<item 60>
Hadashville, Manitoba
Hadashville is a small community in eastern Manitoba, Canada. It is located about 100 kilometres east of Winnipeg on Highway 11, 2 miles north of the
Trans-Canada Highway. Hadashville is located in the Whitemouth River watershed north of the Sandilands Provincial Forest. Administratively, it is part of the
Rural Municipality of Reynolds. It has sandy soil, many farms, and is surrounded by the boreal forest. This Whitemouth River area is very close to the western
edge of the Canadian Shield, and just north of the United States border.
</item 60>

<item 61>
Day's journey
In the Bible, it is not as precisely defined as other Biblical measurements of distance; the distance has been estimated from 32 to 40 kilometers (20 -- 25
miles).
</item 61>

<item 62>
Perry Belmont
He attended Everest Military Academy in Hamden, Connecticut; and graduated from Harvard College in 1872; attended the law school in the University of Berlin;
and graduated from the Columbia Law School in 1876. He was admitted to the bar that same year.
</item 62>

<item 63>
Warren Hill (murderer)
Warren Hill (June 1960 – January 27, 2015) was a prisoner executed in Georgia in the United States. Hill was originally sentenced to life imprisonment for
shooting and killing his girlfriend, Myra Wright, in 1985. He was subsequently sentenced to death for killing his cellmate, Joseph Handspike. In 1990 Hill
killed Handspike in their cell by bludgeoning him to death with a wooden board studded with nails.
</item 63>

<item 64>
Duffield, Virginia
Duffield is a town in Scott County, Virginia, United States. The population was 91 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol (VA)
Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the "Tri-Cities"
region.
</item 64>

<item 65>
Charles Torrey Simpson
Charles Torrey Simpson (Tiskilwa, Illinois June 3, 1846 – Lemon City, Miami, Florida December 17, 1932) was an American botanist, malacologist, and
conservationist. He retired to Florida where he became known for conservation.
</item 65>

<item 66>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 66>

<item 67>
Calvin Coolidge Bridge
The Calvin Coolidge Memorial Bridge is a major crossing of the Connecticut River in western Massachusetts, connecting the towns of Northampton and Hadley. The
bridge carries Route 9 across the river, where it connects to Interstate 91. The bridge is a major bottleneck in Hampshire County—the only major hospital in the
county, Cooley-Dickinson, is located in Northampton on the western side of the bridge. The road approaching the bridge is known as Bridge St. in Northampton
(eastbound) and Russell St. in Hadley (westbound).
</item 67>

<item 68>
J. Percy Priest Dam
J. Percy Priest Dam is a dam in north central Tennessee at river mile 6.8 of the Stones River, a tributary of the Cumberland. It is located about ten miles
(16 km) east of downtown Nashville. The reservoir behind the dam is Percy Priest Lake. It is one of four major flood control reservoirs for the Cumberland; the
others being Wolf Creek Dam, Dale Hollow Dam, and Center Hill Dam.
</item 68>

<item 69>
Where the Heart Is (2000 film)
Her estranged mother Mama Lil (Sally Field), visits after seeing her daughter on television, and disappears with the money donated by well - wishers. Sister
Husband arrives and offers to take in Novalee and Americus. Three years later, Novalee becomes a photographer with the help of Moses. When a tornado blows
through Sequoyah, Sister Husband is killed. In her memory, Novalee shoots a picture of Americus and the still - standing buckeye tree amidst the damage from the
storm. After the funeral, Novalee finds out that she is the beneficiary of Sister's estate, totaling around $40,000. Novalee builds a new home for herself and
Americus on Sister's land.
</item 69>

<item 70>
Frank Synott
Francis Allen "Red" Synott (December 28, 1890 in Chatham, New Brunswick – October 12, 1945 in Boston, Massachusetts) was an ice hockey star of the early 1920s,
playing on the first two United States hockey teams, and winning silver medals with them in 1920 and 1924. Besides the Olympics, he won a world championship
with the U.S. in 1920.
</item 70>

<item 71>
Hod Lisenbee
Lisenbee was born on September 23, 1898, in Clarksville, Tennessee, to John M. Lisenbee and Sarah Adiline Lisenbee, both of Clarksville, the second of six
children. He attended Southwestern Presbyterian University, now Austin Peay State University in Clarksville, Tennessee, and he was married to Ms. Carrie West, a
nurse graduate student. Together they had two daughters.
</item 71>

<item 72>
Bakke Mountain
Bakke Mountain is a summit located in the town of Florida, Massachusetts. It was named for Master Sergeant Roald Bakke, who died in the collapse of Texas Tower
4. The mountain is the scene of wildlife and forest conservation efforts and serves as one of the primary sites of the Hoosac Wind Project. The Bakke Mountain
Wind Farm is a proposed alternative energy wind plant located on the mountain.
</item 72>

<item 73>
Old Sparky
It was the sole means of execution in Florida from 1924 until 2000, when the Florida State Legislature, under pressure from the U.S. Supreme Court, signed
lethal injection into law. Although no one has been executed in this manner since 1999, prisoners awaiting execution on Florida's death row may still be
electrocuted at their request. It is currently located in Florida State Prison on the outskirts of Starke. It was notorious for frequent malfunctions in the
1990s, namely in the cases of Jesse Tafero (executed May 4, 1990), Pedro Medina (executed March 25, 1997) and Allen Lee Davis (executed July 8, 1999).
Reportedly, six - inch flames shot out of Tafero's head and 12 - inch flames shot out of Medina's head, raising the question whether use of the electric chair
was cruel and unusual punishment. After the Medina execution, Florida Attorney General Bob Butterworth commented, ``People who wish to commit murder, they'd
better not do it in the state of Florida because we may have a problem with the electric chair. ''
</item 73>

<item 74>
Ives Estates, Florida
Ives Estates is a census-designated place (CDP) in Miami-Dade County, Florida, United States. The population was 17,586 at the 2000 census.
</item 74>

<item 75>
Pelham High School (Georgia)
Pelham High School is a public high school located in Pelham, Georgia, United States. The school serves grades 9-12 in the Pelham City School District.
</item 75>

<item 76>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 76>

<item 77>
Johnson Fry
Johnson Fry (November 21, 1901 – April 7, 1959), nicknamed "Jay", was a Major League Baseball pitcher who played with the Cleveland Indians for one season. He
pitched in one game during the 1923 Cleveland Indians season on August 24, 1923. A single in his only at-bat left him with a rare MLB career batting average of
1.000.
</item 77>

<item 78>
Joseph Seigenthaler
Joseph Seigenthaler (born 1959) is an American sculptor and video artist who was born in Nashville, Tennessee. He earned a BFA in painting from the Memphis
College of Art in 1981. Shortly after graduating, he freelanced sculpting life-sized wax figures for wax museums, primarily the Music Valley Wax Museum in
Nashville and the Country Music Wax Museum in Tamworth, Australia. He studied ceramic art at the Appalachian Center for Craft in Smithville, Tennessee between
1984 and 1986. In 1990, he received an MFA from Northern Illinois University.
</item 78>

<item 79>
Thelma, Kentucky
Thelma is an unincorporated community in Johnson County, Kentucky, United States. The community was originally known as Buskirk, after a local family. But, when
the community received its first post office on June 5, 1905, it was renamed Thelma after the daughter of Warren Meek. Meek was a successful pioneer in the
newspaper field in the Big Sandy Valley. B
</item 79>

<item 80>
The Devil Went Down to Georgia
The song is written in the key of D minor. Vassar Clements originally wrote the basic melody an octave lower, in a tune called ``Lonesome Fiddle Blues
''released on Clements' self - titled 1975 album on which Charlie Daniels played guitar. The Charlie Daniels Band moved it up an octave and put words to it. The
song's verses are closer to being spoken rather than sung (i.e., recitation), and tell the story of a boy named Johnny, in a variant on the classic deal with
the Devil. The performances of Satan and Johnny are played as instrumental bridges. The song was the band's biggest hit, reaching number three on the Billboard
Hot 100. It is featured in the 1980 film Urban Cowboy, whose choreographer, Patsy Swayze, claims that she set the song's tempo.`` How fast can you dance it?''
Daniels asked. ``How fast can you play it? ''Swayze replied, but considering that the song was recorded in December 1978 and Urban Cowboy was filmed in 1979, it
would have been impossible for Swayze to set the recorded song's tempo.
</item 80>

<item 81>
Tennessee
The state of Tennessee is rooted in the Watauga Association, a 1772 frontier pact generally regarded as the first constitutional government west of the
Appalachians. What is now Tennessee was initially part of North Carolina, and later part of the Southwest Territory. Tennessee was admitted to the Union as the
16th state on June 1, 1796. Tennessee was the last state to leave the Union and join the Confederacy at the outbreak of the U.S. Civil War in 1861. Occupied by
Union forces from 1862, it was the first state to be readmitted to the Union at the end of the war.
</item 81>

<item 82>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 82>

<item 83>
Nickelsville, Virginia
Nickelsville is a town in Scott County, Virginia, United States. The population was 383 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol
(VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the
"Tri-Cities" region.
</item 83>

<item 84>
Finley Stadium
W. Max Finley Stadium (commonly called Finley Stadium) is the home stadium for the University of Tennessee at Chattanooga football team, UTC soccer, and
Chattanooga FC (NPSL), an amateur Division 4 soccer team. The stadium also hosts various high school sports and musical concerts. It is located in Chattanooga,
Tennessee, United States. The stadium, which opened in 1997, has a current capacity of 20,668, and hosted the NCAA Division I National Championship Game from
its opening season through 2009, after which the game moved to Pizza Hut Park in the Dallas suburb of Frisco, Texas.
</item 84>

<item 85>
Arcadia, Tennessee
Arcadia is an unincorporated community located in Sullivan County, Tennessee, just outside Kingsport's eastern city limits. Arcadia, originally known as the
Reedy Creek Settlement, was one of the earliest settlements in present-day Tennessee. Daniel Boone's Wilderness Road ran through this community in 1775. Arcadia
is listed in the National Register of Historical Places which includes the Thomas Fain Plantation. Thomas Fain named his plantation "Arcadia" to which the
surrounding community became known. Arcadia is part of the Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the
Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the Tri-Cities region.
</item 85>

<item 86>
Batson, Texas
Batson is an unincorporated community located on State Highway 105 in southwestern Hardin County, Texas, United States. It is part of the Beaumont–Port Arthur
Metropolitan Statistical Area.
</item 86>

<item 87>
Devil's Courthouse
Devil's Courthouse is a mountain in the Appalachian Mountains of western North Carolina in the United States of America. The mountain is located at the Western
edge of the Pisgah National Forest about 10 miles (16 kilometers) northwest of Brevard and 28 miles (45 kilometers) southwest of Asheville. Located at milepost
422.4 (kilometer 679.8 km) of the Blue Ridge Parkway, the Devil's Courthouse has a moderate/strenuous trail climbing a half mile to its peak where panoramic
views can be seen.
</item 87>

<item 88>
Mycenae, New York
Mycenae is a hamlet in the Town of Manlius, within Onondaga County, USA. It lies at the meeting point of New York Route 5 and Route 290. Mycenae is located at
43° 02' 56" North, 75° 55' 50" West. Presumably the hamlet was named after the ancient Greek city of Mycenae.
</item 88>

<item 89>
Eugene Paul Nassar
Eugene Paul Nassar (20 June 1935 - 7 April 2017), was Professor of English Emeritus of Utica College, Utica, New York, the author of several books of literary
criticism in the close analysis tradition of his teachers, John Crowe Ransom at Kenyon College, Christopher Ricks at Oxford University, Arthur Mizener of
Cornell University, and his critical model and mentor, Cleanth Brooks. He wrote long studies of the figural images in Wallace Stevens, the lyric passages in The
Cantos of Ezra Pound, and of Hart Crane’s The Bridge, along with numerous essays in criticism of poems, drama and fiction. He also edited an anthology of the
illustrations to Dante’s “Inferno,” various essays in sociological criticism, essays and reviews in many journals, and several books. He held the Rhodes
Scholarship and a Fellowship from the National Endowment for the Humanities. Professor Nassar wrote a memoir of growing up in a Lebanese Christian family in the
Italian-American neighborhood of East Utica, NY, entitled "Wind of the Land". Dr. Nassar was founder and former Director of the Ethnic Heritage Studies Center
at Utica College.
</item 89>

<item 90>
Arthur B. Hancock
Arthur Boyd Hancock (June 26, 1875 - April 1, 1957) was an American breeder of Thoroughbred racehorses who established the renowned Claiborne Farm in Paris,
Kentucky.
</item 90>

<item 91>
Thomas Clarke Rye
Thomas Clarke Rye (June 2, 1863September 12, 1953) was an American politician who served as Governor of Tennessee from 1915 to 1919. An ardent supporter of
prohibition of alcoholic beverages, he helped reunify the state's Democratic Party, which had been divided over the
</item 91>

<item 92>
Fatal Bond
Fatal Bond is a 1991 Australian erotic thriller film, directed by Vince Monton, starring Linda Blair and Jerome Ehlers. It was filmed in the Northern Beaches
area of Sydney, Australia, including Narrabeen Caravan Park.
</item 92>

<item 93>
Davidson, New South Wales
Davidson is a suburb of northern Sydney, in the state of New South Wales, Australia. Davidson is located 20 kilometres north-east of the Sydney central business
district, in the local government area of Northern Beaches Council. Davidson is considered to be part of the Forest District, colloquially known as "The
Forest", which is part of the Northern Beaches area of Sydney. It is known to be the smallest suburb of the Northern beaches, while also being isolated, quiet,
and primary known as a residential area with beautiful parks, bush walks and views of the city.
</item 93>

<item 94>
Felix Ives Batson
Born in Dickson County, Tennessee, he later moved to Clarksville, Arkansas and established a law practice. He was admitted to the bar in 1841 and was one of the
first attorneys in Johnson County. From 1853 to 1858 he was a circuit judge for the Fourth Judicial Circuit of Arkansas. In 1858 he served as a justice of the
Arkansas Supreme Court, a position he resigned in 1860. Batson as a delegate to Arkansas Secession Convention prior to the Civil War in 1861 and voted for
secession. During the American Civil War, he represented the First Congressional District of northwest Arkansas in the First Confederate Congress and the Second
Confederate Congress House of Representatives. Batson defeated well known Arkansas politician Hugh French Thomason to win election in November 1861.
</item 94>

<item 95>
Marvin Felix Camillo
Marvin Felix Camillo (born 1937, Newark, New Jersey – January 22, 1988, La Rochelle, France) was an American theater director and actor, noted for his founding
of The Family theater company, a group in New York largely made up of ex-convicts.
</item 95>

<item 96>
Tennessee
Tennessee was admitted to the Union on June 1, 1796 as the 16th state. It was the first state created from territory under the jurisdiction of the United States
federal government. Apart from the former Thirteen Colonies only Vermont and Kentucky predate Tennessee's statehood, and neither was ever a federal territory.
The state boundaries, according to the Constitution of the State of Tennessee, Article I, Section 31, stated that the beginning point for identifying the
boundary was the extreme height of the Stone Mountain, at the place where the line of Virginia intersects it, and basically ran the extreme heights of mountain
chains through the Appalachian Mountains separating North Carolina from Tennessee past the Indian towns of Cowee and Old Chota, thence along the main ridge of
the said mountain (Unicoi Mountain) to the southern boundary of the state; all the territory, lands and waters lying west of said line are included in the
boundaries and limits of the newly formed state of Tennessee. Part of the provision also stated that the limits and jurisdiction of the state would include
future land acquisition, referencing possible land trade with other states, or the acquisition of territory from west of the Mississippi River.
</item 96>

<item 97>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 97>

<item 98>
Aeson
During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias
murdered their infant son Promachus.
</item 98>

<item 99>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 99>

<item 100>
Nolensville, Tennessee
Nolensville is a town in Williamson County, Tennessee. The population was 5,861 at the 2010 census. It was established in 1797 by William Nolen, a veteran of
the American Revolutionary War. Located in Middle Tennessee, it is about 22 miles southeast of Nashville, Tennessee. The town was re-incorporated in 1996.
</item 100>
=== END ITEM id=b9e5de9073c6b4fb ===

=== ITEM id=4220d1573b29824a ===
Gold sentences and facts:
Sentence 0: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 0.0: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin.
  Fact 0.1: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 0.2: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 0.3: John C. Petersen was re-elected the next year as a "Greenback Democrat".
  Fact 0.4: John C. Petersen was re-elected even though he was opposed by a Democrat.
Sentence 1: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 1.0: Quinn was born in Green Bay, Wisconsin.
  Fact 1.1: Quinn was a realtor.
  Fact 1.2: Quinn served on the Green Bay Common Council.
  Fact 1.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 1.4: Quinn served on the local Board of Education.
  Fact 1.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 1.6: Quinn was a Republican.
Sentence 2: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 2.0: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin.
  Fact 2.1: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 2.2: Pulaski High School serves students in grades 9 through 12.
  Fact 2.3: The mascot of Pulaski High School is the Red Raider.
Sentence 3: Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus and a wholly owned subsidiary of Oshkosh Corporation. Pierce was acquired by Oshkosh in 1996 and is currently the largest fire apparatus company in the world. The company was founded in 1913 by Humphrey Pierce and his son Dudley as the Pierce Auto Body Works Inc., and concentrated on building custom truck bodies for the Ford Model T. The first production facility was designed in 1917 and enlarged in 1918 by architect Wallace W. DeLong. From the 1960s to the early 1980s, Pierce was primarily known for building custom bodies on commercial and other manufacturer's custom chassis, and was considered an original equipment manufacturer (OEM).
  Fact 3.0: Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus.
  Fact 3.1: Pierce Manufacturing is a wholly owned subsidiary of Oshkosh Corporation.
  Fact 3.2: Oshkosh acquired Pierce in 1996.
  Fact 3.3: Pierce Manufacturing is currently the largest fire apparatus company in the world.
  Fact 3.4: Pierce Manufacturing was founded in 1913 by Humphrey Pierce and his son Dudley.
  Fact 3.5: Pierce Manufacturing was founded as the Pierce Auto Body Works Inc.
  Fact 3.6: The company concentrated on building custom truck bodies for the Ford Model T.
  Fact 3.7: The first production facility was designed in 1917.
  Fact 3.8: The first production facility was enlarged in 1918 by architect Wallace W. DeLong.
  Fact 3.9: From the 1960s to the early 1980s, Pierce was primarily known for building custom bodies on commercial and other manufacturers' custom chassis.
  Fact 3.10: Pierce was considered an original equipment manufacturer (OEM).

Retrieved items:
<item 1>
Miller Brewing Company
The Miller Brewing Company is an American beer brewing company headquartered in Milwaukee, Wisconsin. The company has brewing facilities in Albany, Georgia;
Chippewa Falls, Wisconsin; Fort Worth, Texas; Irwindale, California; Milwaukee, Wisconsin; and Trenton, Ohio. On July 1, 2008, SABMiller formed MillerCoors, a
joint venture with rival Molson Coors to consolidate the production and distribution of its products in the United States, with each parent company's corporate
operations and international operations to remain separate and independent of the joint venture.
</item 1>

<item 2>
Finley, Washington
Finley is a census-designated place (CDP) in Benton County, Washington, United States. The population was 6,012 at the 2010 census. It is located to the
southeast of the larger city of Kennewick.
</item 2>

<item 3>
Cascade City
Cascade City or Cascade was a Canadian Pacific Railway construction era boom town in the Boundary Country of the West Kootenay region of British Columbia,
Canada. Because of its location near the Canada–United States border, it was also called the "Gateway to the Boundary Country".
</item 3>

<item 4>
Puente Hills Mall
Puente Hills Mall, located in the City of Industry, California, United States, is a major regional shopping center in the San Gabriel Valley region of Los
Angeles County. It is most famous for serving as the filming site for the Twin Pines / Lone Pine Mall for the 1985 movie Back to the Future starring Michael J.
Fox and Christopher Lloyd.
</item 4>

<item 5>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 5>

<item 6>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 6>

<item 7>
Naselle, Washington
Naselle is a census-designated place (CDP) in Pacific County, Washington, United States. The population was 419 at the 2010 census. Though very near Columbia
River's estuary, the valley's Naselle River flows west into nearby Willapa Bay and then into the Pacific Ocean. Close about the town lie the evergreen-covered
Willapa Hills. The river's name has been spelled Nasel and Nasal. An early settler along the river called it the Kenebec. The name comes from the Nisal Indians,
a Chinookan tribe formerly residing on the river.
</item 7>

<item 8>
Seattle
Seattle remained the corporate headquarters of Boeing until 2001, when the company separated its headquarters from its major production facilities; the
headquarters were moved to Chicago. The Seattle area is still home to Boeing's Renton narrow-body plant (where the 707, 720, 727, and 757 were assembled, and
the 737 is assembled today) and Everett wide-body plant (assembly plant for the 747, 767, 777, and 787). The company's credit union for employees, BECU, remains
based in the Seattle area, though it is now open to all residents of Washington.
</item 8>

<item 9>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 9>

<item 10>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 10>

<item 11>
Pinellas County, Florida
Pinellas County is a county located in the state of Florida. As of the 2010 census, the population was 916,542. The county is part of the Tampa -- St.
Petersburg -- Clearwater, Florida Metropolitan Statistical Area. Clearwater is the county seat, and St. Petersburg is the largest city.
</item 11>

<item 12>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 12>

<item 13>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 13>

<item 14>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 14>

<item 15>
Pierce Manufacturing
Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus and a wholly owned subsidiary of Oshkosh
Corporation. Pierce was acquired by Oshkosh in 1996 and is currently the largest fire apparatus company in the world. The company was founded in 1913 by
Humphrey Pierce and his son Dudley as the Pierce Auto Body Works Inc., and concentrated on building custom truck bodies for the Ford Model T. The first
production facility was designed in 1917 and enlarged in 1918 by architect Wallace W. DeLong. From the 1960s to the early 1980s, Pierce was primarily known for
building custom bodies on commercial and other manufacturer's custom chassis, and was considered an original equipment manufacturer (OEM).
</item 15>

<item 16>
Holcomb, Washington
Holcomb is a small unincorporated community on Highway 6 in Pacific County, Washington, United States, about 6 miles southeast of Raymond. It was founded as a
stop on the Northern Pacific Railroad line and named after a company official.
</item 16>

<item 17>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 17>

<item 18>
Susie, Washington
Susie is an unincorporated community in Benton County, Washington, United States, located approximately 25 miles southwest of Othello on the Hanford Nuclear
Reservation.
</item 18>

<item 19>
College Place, Washington
College Place is a city in Walla Walla County, Washington, United States next to Walla Walla, Washington. The population was 8,765 at the time of the 2010
census.
</item 19>

<item 20>
Elliott Bay
Elliott Bay is a part of the Central Basin region of Puget Sound in the U.S. state of Washington that extends southeastward between West Point in the north and
Alki Point in the south. Seattle was founded on this body of water in the 1850s and has since grown to encompass it completely. The waterway it provides to the
Pacific Ocean has served as a key element of the city's economy, enabling the Port of Seattle to become one of the busiest ports in the United States.
</item 20>
=== END ITEM id=4220d1573b29824a ===
