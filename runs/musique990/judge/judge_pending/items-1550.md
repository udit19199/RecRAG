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

=== ITEM id=91485a5073a3c029 ===
Gold sentences and facts:
Sentence 0: The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s, leading to the American Revolution. The independent nation collected taxes on imports (``tariffs ''), whiskey, and (for a while) on glass windows. States and localities collected poll taxes on voters and property taxes on land and commercial buildings. There are state and federal excise taxes. State and federal inheritance taxes began after 1900, while the states (but not the federal government) began collecting sales taxes in the 1930s. The United States imposed income taxes briefly during the Civil War and the 1890s. In 1913, the 16th Amendment was ratified, permanently legalizing an income tax.
  Fact 0.0: The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s.
  Fact 0.1: The colonial protest against British taxation policy led to the American Revolution.
  Fact 0.2: The independent nation collected taxes on imports ('tariffs').
  Fact 0.3: The independent nation collected taxes on whiskey.
  Fact 0.4: The independent nation collected taxes on glass windows for a while.
  Fact 0.5: States and localities collected poll taxes on voters.
  Fact 0.6: States and localities collected property taxes on land and commercial buildings.
  Fact 0.7: There are state and federal excise taxes.
  Fact 0.8: State and federal inheritance taxes began after 1900.
  Fact 0.9: The states, but not the federal government, began collecting sales taxes in the 1930s.
  Fact 0.10: The United States imposed income taxes briefly during the Civil War.
  Fact 0.11: The United States imposed income taxes briefly during the 1890s.
  Fact 0.12: In 1913, the 16th Amendment was ratified.
  Fact 0.13: The 16th Amendment permanently legalized an income tax.
Sentence 1: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 1.0: In 1864, as feared by Jeremy F. Gilmer, Atlanta became the target of a major Union invasion.
  Fact 1.1: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 1.2: The battles in metropolitan Atlanta included the Battle of Peachtree Creek.
  Fact 1.3: The battles in metropolitan Atlanta included the Battle of Atlanta.
  Fact 1.4: The battles in metropolitan Atlanta included the Battle of Ezra Church.
  Fact 1.5: The battles in metropolitan Atlanta included the Battle of Jonesboro.
  Fact 1.6: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 1.7: Hood evacuated Atlanta after a five-week siege mounted by Union Gen. William Sherman.
  Fact 1.8: Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 2: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 2.0: 'Dunn Dunn' was produced by Born Immaculate and DJ Pooh.
  Fact 2.1: 'Dunn Dunn' is the second single from Shawty Lo's debut solo album, 'Units in the City'.
  Fact 2.2: Part of Shawty Lo's third single, 'Foolish,' is played at the end of 'Dunn Dunn'.
  Fact 2.3: At the end of the 'Dunn Dunn' video, 'to be continued' is seen on the screen.
Sentence 3: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 3.0: The discography of Shawty Lo covers an American hip hop recording artist from Atlanta, Georgia.
  Fact 3.1: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 3.2: The discography of Shawty Lo consists of one studio album.
  Fact 3.3: The discography of Shawty Lo consists of one posthumous album.
  Fact 3.4: The discography of Shawty Lo consists of 15 mixtapes.
  Fact 3.5: The discography of Shawty Lo consists of 20 singles, including 12 as a featured artist.

Retrieved items:
<item 1>
Daniel Dunklin
Daniel Dunklin (January 14, 1790 – August 25, 1844) was the fifth Governor of Missouri, serving from 1832 to 1836. He also served as the state's third
Lieutenant Governor. Dunklin is considered the "Father of Public Schools" in Missouri. Dunklin was also the father-in-law of Missouri Lieutenant Governor
Franklin Cannon. Dunklin County, in the Missouri bootheel, is named so in his honor.
</item 1>

<item 2>
Louis F. Burns
Louis Francis Burns (January 2, 1920 – May 20, 2012) (Osage) was an American historian, author, and teacher, a leading expert on the history, mythology and
culture of the Osage Nation. Burns wrote more than a dozen books and scholarly works on the Osage people. In 2002 he was inducted into the Oklahoma Historians
Hall of Fame.
</item 2>

<item 3>
History of taxation in the United States
Congress enacted an income tax in October 1913 as part of the Revenue Act of 1913, levying a 1% tax on net personal incomes above $3,000, with a 6% surtax on
incomes above $500,000. By 1918, the top rate of the income tax was increased to 77% (on income over $1,000,000, equivalent of 15,300,000 in 2012 dollars) to
finance World War I. The average rate for the rich however, was only 15%. The top marginal tax rate was reduced to 58% in 1922, to 25% in 1925 and finally to
24% in 1929. In 1932 the top marginal tax rate was increased to 63% during the Great Depression and steadily increased, reaching 94% (on all income over
$200,000, equivalent of 2,500,000 in 2012 dollars) in 1945. During World War II, Congress introduced payroll withholding and quarterly tax payments.
</item 3>

<item 4>
Bartholomew Dillon
Sir Bartholomew Dillon (died 1533) was a leading Irish judge of the sixteenth century who held the offices of Chief Baron of the Irish Exchequer and Chief
Justice of the King's Bench in Ireland.
</item 4>

<item 5>
History of taxation in the United States
The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s, leading to the American Revolution.
The independent nation collected taxes on imports (``tariffs ''), whiskey, and (for a while) on glass windows. States and localities collected poll taxes on
voters and property taxes on land and commercial buildings. There are state and federal excise taxes. State and federal inheritance taxes began after 1900,
while the states (but not the federal government) began collecting sales taxes in the 1930s. The United States imposed income taxes briefly during the Civil War
and the 1890s. In 1913, the 16th Amendment was ratified, permanently legalizing an income tax.
</item 5>

<item 6>
G. Homer Durham
George Homer Durham (February 4, 1911 – January 10, 1985) was an American academic administrator and was a general authority of The Church of Jesus Christ of
Latter-day Saints (LDS Church) from 1977 until his death.
</item 6>

<item 7>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 7>

<item 8>
Col. Crawford Burn Site Monument
The Colonel Crawford Burn Site Monument is a war monument in rural Wyandot County, Ohio, United States. Placed in the 1870s, it commemorates the death by
burning of Colonel William Crawford during the concluding years of the American Revolution. The stone monument itself was long the subject of local interest,
and it has been named a historic site.
</item 8>

<item 9>
Battle of Bunker Hill
Battle of Bunker Hill Part of the American Revolutionary War Death of General Warren at the Battle of Bunker Hill by John Trumbull Date June 17, 1775 Location
Charlestown, Massachusetts 42 ° 22 ′ 34.9 ''N 71 ° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Coordinates: 42 ° 22 ′ 34.9 ''N 71
° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Result Pyrrhic British victory Territorial changes British capture Charlestown
Peninsula Belligerents United Colonies Connecticut Massachusetts New Hampshire Rhode Island Great Britain Commanders and leaders William Prescott Israel Putnam
Joseph Warren † John Stark William Howe Thomas Gage Sir Robert Pigot James Abercrombie † Henry Clinton Samuel Graves John Pitcairn † Strength ~ 2,400 3,000 +
Casualties and losses 115 killed,
</item 9>

<item 10>
Abraham Davenport
Abraham Davenport (1715 – November 20, 1789) was an American politician who served in the Connecticut Governor's Council during the American Revolution, and as
a colonel in the Connecticut state militia. He is famous for his response to his colleagues during New England's Dark Day, which many feared was a sign that the
Last Judgment was approaching. His response was: "I am against adjournment. The day of judgment is either approaching, or it is not. If it is not, there is no
cause for an adjournment; if it is, I choose to be found doing my duty. I wish therefore that candles may be brought."
</item 10>

<item 11>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 11>

<item 12>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 12>

<item 13>
Dunn Spur
Dunn Spur () is a prominent rock spur which descends from Mount Blackburn and extends for along the north side of Van Reeth Glacier, in the Queen Maud Mountains
of Antarctica. It was mapped by the United States Geological Survey from surveys and from U.S. Navy air photos, 1960–63, and was named by the Advisory Committee
on Antarctic Names for Thomas H. Dunn of U.S. Navy Squadron VX-6, an aircrewman on photographic aircraft over Antarctica on Operation Deep Freeze 1964, 1966 and
1967.
</item 13>

<item 14>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 14>

<item 15>
Gerold C. Dunn
Gerold Camarillo Dunn (July 11, 1911 – July 19, 1980) was an American attorney and jurist, who served as an Associate Justice of the California Court of Appeal
for the Second Appellate District in Division 4 from 1968 to 1977 and a Judge of the Los Angeles County Superior Court from 1967 to 1968. Dunn was appointed to
both posts by California Governor Ronald Reagan.
</item 15>

<item 16>
Inland Revenue
The Inland Revenue was, until April 2005, a department of the British Government responsible for the collection of direct taxation, including income tax,
national insurance contributions, capital gains tax, inheritance tax, corporation tax, petroleum revenue tax and stamp duty. More recently, the Inland Revenue
also administered the Tax Credits schemes, whereby monies, such as Working Tax Credit (WTC) and Child Tax Credit (CTC), are paid by the Government into a
recipient's bank account or as part of their wages. The Inland Revenue was also responsible for the payment of child benefit.
</item 16>

<item 17>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 17>

<item 18>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 18>

<item 19>
Spontaneous human combustion
In December 2010, the death of Michael Faherty in County Galway, Ireland, was recorded as ``spontaneous combustion ''by the coroner. The doctor, Ciaran
McLoughlin, made this statement at the inquiry into the death:`` This fire was thoroughly investigated and I'm left with the conclusion that this fits into the
category of spontaneous human combustion, for which there is no adequate explanation.''
</item 19>

<item 20>
Thomas Tudor Tucker
Thomas Tudor Tucker (June 25, 1745 – May 2, 1828) was a Bermuda-born American physician and politician representing Charleston, South Carolina. He was elected
from South Carolina in both the Continental Congress and the U.S. House. He later was appointed as Treasurer of the United States and served from 1801 to his
death in 1828, establishing a record as the longest-serving Treasurer.
</item 20>
=== END ITEM id=91485a5073a3c029 ===

=== ITEM id=2fd938ca7f96aaa2 ===
Gold sentences and facts:
Sentence 0: WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
  Fact 0.0: WEKL is known on-air as "102.3 K-Love".
  Fact 0.1: WEKL is a Contemporary Christian radio station in the United States.
  Fact 0.2: WEKL is licensed by the Federal Communications Commission (FCC) to Augusta, Georgia.
  Fact 0.3: WEKL broadcasts on 102.3 MHz.
  Fact 0.4: WEKL broadcasts with an ERP of 1.5 kW.
  Fact 0.5: WEKL's studios are located at the Augusta Corporate Center.
  Fact 0.6: WEKL's studios are located with the market's other iHeartMedia owned sister stations in Augusta.
  Fact 0.7: WEKL's transmitter is located in Augusta near Fort Gordon.
Sentence 1: Grant Park was established in 1883 when Lemuel P. Grant, a successful engineer and businessman, gave the city of Atlanta 100 acres (40 ha) in the newly developed ``suburb ''where he lived. In 1890, the city acquired another 44 acres (18 ha) for the park and appointed its first park commissioner, Sidney Root. In 1903, the Olmsted Brothers (sons of Frederick Law Olmsted) were hired to create a plan for the park. The original park included a lake, named Lake Abana, to handle storm - water runoff.
  Fact 1.0: Grant Park was established in 1883.
  Fact 1.1: Lemuel P. Grant, a successful engineer and businessman, gave the city of Atlanta 100 acres (40 ha) in the newly developed suburb where he lived.
  Fact 1.2: In 1890, the city of Atlanta acquired another 44 acres (18 ha) for Grant Park.
  Fact 1.3: In 1890, the city of Atlanta appointed its first park commissioner, Sidney Root.
  Fact 1.4: In 1903, the Olmsted Brothers (sons of Frederick Law Olmsted) were hired to create a plan for Grant Park.
  Fact 1.5: The original Grant Park included a lake named Lake Abana.
  Fact 1.6: Lake Abana was included to handle storm-water runoff.
Sentence 2: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 2.0: The largest municipality by population in Georgia is Atlanta, with 420,003 residents.
  Fact 2.1: The smallest municipality by population in Georgia is Edge Hill, with 24 residents.
  Fact 2.2: The largest municipality by land area in Georgia is Augusta, a consolidated city-county.
  Fact 2.3: Augusta spans 302.47 sq mi (783.4 km).
  Fact 2.4: Edge Hill is tied for the smallest municipality by land area in Georgia, at 0.18 sq mi (0.47 km).
  Fact 2.5: Santa Claus is tied for the smallest municipality by land area in Georgia, at 0.18 sq mi (0.47 km).

Retrieved items:
<item 1>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 1>

<item 2>
Jefferson Memorial Forest
The Jefferson Memorial Forest is a forest located in southwest Louisville, Kentucky, in the Knobs region of Kentucky. At , it is the largest municipal urban
forest in the United States.
</item 2>

<item 3>
McCormick Row House District
The McCormick Row House District is a group of houses located in the Lincoln Park community area in Chicago, Illinois, USA. It sits between East and West parts
of DePaul University's Lincoln Park Campus and is independent from the school. They were built between 1884 and 1889 and used by the McCormick Theological
Seminary to gain rental income. They were designed in the Queen Anne Style by the A. M. F. Colton and Son architects and joined the list of Chicago Landmarks
May 4, 1971. The McCormick Row House District also lies within the boundaries of the Sheffield Historic District.
</item 3>

<item 4>
Grant Park, Atlanta
Grant Park was established in 1883 when Lemuel P. Grant, a successful engineer and businessman, gave the city of Atlanta 100 acres (40 ha) in the newly
developed ``suburb ''where he lived. In 1890, the city acquired another 44 acres (18 ha) for the park and appointed its first park commissioner, Sidney Root. In
1903, the Olmsted Brothers (sons of Frederick Law Olmsted) were hired to create a plan for the park. The original park included a lake, named Lake Abana, to
handle storm - water runoff.
</item 4>

<item 5>
PK Park
PK Park is named after former Oregon athletic director Pat Kilkenny, whose donations helped to fund the stadium. Designed by sport architect DLR Group, PK Park
has 3,000 fixed seats in the main seating bowl and a total capacity of 4,000 spectators. Fan amenities include a video board, landscaped areas for hospitality,
a tiered party plaza called "Fowl Territory", a picnic plaza, and eight upper level suites. It is located just east of Autzen Stadium; the baseball park was
built on the northeast section of the football stadium's parking lot.
</item 5>

<item 6>
WRMN
WRMN (1410 AM) is an American radio station licensed to serve the community of Elgin, Illinois. The station's broadcast license is held by Elgin Community
Broadcasting LLC.
</item 6>

<item 7>
New York City
In its 2013 ParkScore ranking, The Trust for Public Land reported that the park system in New York City was the second best park system among the 50 most
populous U.S. cities, behind the park system of Minneapolis. ParkScore ranks urban park systems by a formula that analyzes median park size, park acres as
percent of city area, the percent of city residents within a half-mile of a park, spending of park services per resident, and the number of playgrounds per
10,000 residents.
</item 7>

<item 8>
Patch Grove, Wisconsin
Patch Grove is a village in Grant County, Wisconsin, United States. The population was 198 at the 2010 census. The village is located within the Town of Patch
Grove.
</item 8>

<item 9>
Grant Park, Atlanta
Grant Park refers to the oldest city park in Atlanta, Georgia, United States, as well as the Victorian neighborhood surrounding it.
</item 9>

<item 10>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 10>

<item 11>
Downing Park (Newburgh, New York)
Downing Park is the largest of several public parks in the city of Newburgh, New York, United States. The park was designed in the late 19th century by
Frederick Law Olmsted and Calvert Vaux, who gave the design to the city on the condition it would be named after their mentor, Andrew Jackson Downing, a
Newburgh native who had died in a steamboat accident on the Hudson River in 1852.
</item 11>

<item 12>
Boston
Boston Common, located near the Financial District and Beacon Hill, is the oldest public park in the United States. Along with the adjacent Boston Public
Garden, it is part of the Emerald Necklace, a string of parks designed by Frederick Law Olmsted to encircle the city. The Emerald Necklace includes Jamaica
Pond, Boston's largest body of freshwater, and Franklin Park, the city's largest park and home of the Franklin Park Zoo. Another major park is the Esplanade,
located along the banks of the Charles River. The Hatch Shell, an outdoor concert venue, is located adjacent to the Charles River Esplanade. Other parks are
scattered throughout the city, with the major parks and beaches located near Castle Island; in Charlestown; and along the Dorchester, South Boston, and East
Boston shorelines.
</item 12>

<item 13>
Lewis A. Grant
Lewis Addison Grant (January 17, 1828 – March 20, 1918) was a teacher, lawyer, soldier in the Union Army during the American Civil War, and later United States
Assistant Secretary of War. He was among the leading officers from the state of Vermont, and received the Medal of Honor for "personal gallantry and
intrepidity."
</item 13>

<item 14>
35 East Wacker
35 East Wacker, also known as the Jewelers' Building, is a 40-story historic building in the Loop community area of Chicago, Illinois, United States, located at
the intersections of Wabash Avenue, and facing the Chicago River. It was built from 1925 to 1927, and was co-designed by Joachim G. Giaver and Frederick P.
Dinkelberg. It was once considered to be the tallest building in the world outside New York City. Formerly the Pure Oil Building and North American Life
Insurance Building, 35 East Wacker was listed in 1978 as a contributing property to the Michigan–Wacker Historic District on the National Register of Historic
Places, and was designated a Chicago Landmark on February 9, 1994.
</item 14>

<item 15>
Lexington, Illinois
Lexington is a city in McLean County, Illinois, United States. The population was 2,060 at the 2010 census. There are two theories regarding the etymology of
the city name. One says it was named for the Battle of Lexington, where General Gridley's father fought. and the other that it was named for the home town of
James Brown, the town's co-founder.
</item 15>

<item 16>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 16>

<item 17>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 17>

<item 18>
WIKK
WIKK (103.5 FM, "The Eagle") is a radio station broadcasting a classic rock format and licensed to serve the community of Newton, Illinois, United States. The
station is currently owned by Forcht Broadcasting and features programming from Westwood One.
</item 18>

<item 19>
Oak Street Beach
Oak Street Beach is located on North Lake Shore Drive in Chicago, Illinois, on the shore of Lake Michigan. One of a series of Chicago beaches, the Chicago Park
District defines Oak Street Beach as the area from approximately 1550 North Lake Shore Drive to 500 North Lake Shore Drive, including Ohio Street Beach, the
South Ledge, a concrete path running from Ohio Street beach to the Oak Street Curve, Oak Street Beachstro Restaurant, Oak Street Beach proper, the "North
Ledge", and a concrete path running from Oak Street Beach to North Avenue Beach.
</item 19>

<item 20>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 20>
=== END ITEM id=2fd938ca7f96aaa2 ===

=== ITEM id=225ed9afa857fa92 ===
Gold sentences and facts:
Sentence 0: "Scars" is the second single from the band Papa Roach's fourth album, "Getting Away with Murder", and seventh released single in total. As with several of their other songs, Papa Roach has performed "Scars" live with Spanish lyrics.
  Fact 0.0: 'Scars' is the second single from Papa Roach's fourth album, 'Getting Away with Murder'.
  Fact 0.1: 'Scars' is the seventh released single by Papa Roach in total.
  Fact 0.2: Papa Roach has performed 'Scars' live with Spanish lyrics.
  Fact 0.3: Papa Roach has performed several of their other songs live with Spanish lyrics.
Sentence 1: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 1.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 1.1: Papa Roach was formed in 1993.
  Fact 1.2: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix.
  Fact 1.3: The original lineup of Papa Roach included guitarist Jerry Horton.
  Fact 1.4: The original lineup of Papa Roach included drummer Dave Buckner.
  Fact 1.5: The original lineup of Papa Roach included bassist Will James.
  Fact 1.6: The original lineup of Papa Roach included trombonist Ben Luther.
Sentence 2: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 2.0: The city of San Diego had a population of 1,307,402 according to the 2010 census.
  Fact 2.1: The city of San Diego covers a land area of 372.1 square miles (963.7 km2).
  Fact 2.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 2.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 2.4: The urban area of San Diego is the third-largest urban area in California, after the Los Angeles metropolitan area and the San Francisco metropolitan area.
  Fact 2.5: The Los Angeles and San Francisco metropolitan areas, along with the Riverside-San Bernardino area, form metropolitan areas in California larger than the San Diego metropolitan area.
  Fact 2.6: Those larger California metropolitan areas had a total population of 3,095,313 at the 2010 census.
Sentence 3: Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation). The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death metal label.
  Fact 3.0: Pathology is an American death metal band from San Diego, California.
  Fact 3.1: Pathology was formed in 2006 by drummer Dave Astor.
  Fact 3.2: Dave Astor was previously with The Locust.
  Fact 3.3: Dave Astor was previously with Cattle Decapitation.
  Fact 3.4: Pathology was signed to Victory Records for an over three-year period.
  Fact 3.5: Pathology is now signed to Sevared Records.
  Fact 3.6: Sevared Records is an independent New York-based death metal label.

Retrieved items:
<item 1>
Infest (album)
Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and
became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping
and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a
Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to
date.
</item 1>

<item 2>
New York City
In its 2013 ParkScore ranking, The Trust for Public Land reported that the park system in New York City was the second best park system among the 50 most
populous U.S. cities, behind the park system of Minneapolis. ParkScore ranks urban park systems by a formula that analyzes median park size, park acres as
percent of city area, the percent of city residents within a half-mile of a park, spending of park services per resident, and the number of playgrounds per
10,000 residents.
</item 2>

<item 3>
J. Mark Scearce
J. Mark Scearce was born in Edina, Missouri and grew up in neighboring Kirksville. There he graduated high school in 1979, and attended Northeast Missouri State
University (now Truman State), graduating in 1983. At NMSU he triple-majored in music theory, horn performance, and philosophy & religion.
</item 3>

<item 4>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 4>

<item 5>
University of Kansas
The city management and urban policy program was ranked first in the nation, and the special education program second, by U.S. News & World Report's 2016
rankings. USN&WR also ranked several programs in the top 25 among U.S. universities.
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
Seattle
Seattle is considered the home of grunge music, having produced artists such as Nirvana, Soundgarden, Alice in Chains, Pearl Jam, and Mudhoney, all of whom
reached international audiences in the early 1990s. The city is also home to such varied artists as avant-garde jazz musicians Bill Frisell and Wayne Horvitz,
hot jazz musician Glenn Crytzer, hip hop artists Sir Mix-a-Lot, Macklemore, Blue Scholars, and Shabazz Palaces, smooth jazz saxophonist Kenny G, classic rock
staples Heart and Queensrÿche, and alternative rock bands such as Foo Fighters, Harvey Danger, The Presidents of the United States of America, The Posies,
Modest Mouse, Band of Horses, Death Cab for Cutie, and Fleet Foxes. Rock musicians such as Jimi Hendrix, Duff McKagan, and Nikki Sixx spent their formative
years in Seattle.
</item 7>

<item 8>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 8>

<item 9>
Medical College of Georgia
The Medical College of Georgia (often referred to as MCG) is the flagship medical school of the University System of Georgia, the state's only public medical
school, and one of the top 10 largest medical schools in the United States. Established in 1828 as the Medical Academy of Georgia, MCG is the oldest and
founding school of Augusta University. It is the third - oldest medical school in the Southeast and the 13th oldest in the nation. With 22 departments, it
offers both a Doctor of Medicine (MD) as well as MD - PhD, MD - MPH, and MD - MBA degrees. Its ranking in research is # 83, and its ranking in primary care is
Not Published.
</item 9>

<item 10>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 10>

<item 11>
Houston
The Baylor College of Medicine has annually been considered within the top ten medical schools in the nation; likewise, the MD Anderson Cancer Center has
consistently ranked as one of the top two U.S. hospitals specializing in cancer care by U.S. News & World Report since 1990. The Menninger Clinic, a renowned
psychiatric treatment center, is affiliated with Baylor College of Medicine and The Methodist Hospital System. With hospital locations nationwide and
headquarters in Houston, the Triumph Healthcare hospital system is the third largest long term acute care provider nationally.
</item 11>

<item 12>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 12>

<item 13>
Papa Roach
Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry
Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
</item 13>

<item 14>
Jacoby Shaddix
Shaddix served as the host of the MTV show "Scarred" for the entirety of the show's cycle, presenting both seasons and all 20 episodes of the show, which
spanned from April 10 to September 18, 2007. Shaddix would ultimately leave the show due to touring demands with Papa Roach. The name of the show was based on
the Papa Roach song "Scars".
</item 14>

<item 15>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 15>

<item 16>
Scars (Papa Roach song)
"Scars" is the second single from the band Papa Roach's fourth album, "Getting Away with Murder", and seventh released single in total. As with several of their
other songs, Papa Roach has performed "Scars" live with Spanish lyrics.
</item 16>

<item 17>
Pathology (band)
Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation).
The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death
metal label.
</item 17>

<item 18>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 18>

<item 19>
Pennsylvania
Pennsylvania is the 33rd - largest state by area, and the 6th-most populous state according to the last official US census count in 2010. It is the 9th-most
densely populated of the 50 states. Pennsylvania's two most populous cities are Philadelphia (1,567,872), and Pittsburgh (303,625). The state capital and its
10th largest city is Harrisburg. Pennsylvania has 140 miles (225 km) of waterfront along Lake Erie and the Delaware Estuary.
</item 19>

<item 20>
London
London is home to five major medical schools – Barts and The London School of Medicine and Dentistry (part of Queen Mary), King's College London School of
Medicine (the largest medical school in Europe), Imperial College School of Medicine, UCL Medical School and St George's, University of London – and has a large
number of affiliated teaching hospitals. It is also a major centre for biomedical research, and three of the UK's five academic health science centres are based
in the city – Imperial College Healthcare, King's Health Partners and UCL Partners (the largest such centre in Europe).
</item 20>
=== END ITEM id=225ed9afa857fa92 ===

=== ITEM id=182ba935e02c2cb8 ===
Gold sentences and facts:
Sentence 0: Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
  Fact 0.0: Another common measurement of personal income is the mean household income.
  Fact 0.1: Unlike the median household income, which divides all households in two halves, the mean income is the average income earned by American households.
  Fact 0.2: For mean income, the income of all households is divided by the number of all households.
  Fact 0.3: The mean income is usually more affected by the relatively unequal distribution of income, which tilts towards the top.
  Fact 0.4: As a result, the mean tends to be higher than the median income.
  Fact 0.5: The top earning households boost the mean income.
  Fact 0.6: According to the US Census Bureau 2014 Annual Social and Economic Supplement, the mean household income in the United States was $72,641.
Sentence 1: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and was later syndicated to cable television for rebroadcast.
  Fact 1.0: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film.
  Fact 1.1: The Wild Women of Chastity Gulch was directed by Philip Leacock.
  Fact 1.2: The Wild Women of Chastity Gulch stars Priscilla Barnes.
  Fact 1.3: The Wild Women of Chastity Gulch stars Lee Horsley.
  Fact 1.4: The Wild Women of Chastity Gulch stars Joan Collins.
  Fact 1.5: The Wild Women of Chastity Gulch stars Donny Osmond.
  Fact 1.6: The Wild Women of Chastity Gulch stars Morgan Brittany.
  Fact 1.7: The Wild Women of Chastity Gulch stars Lisa Whelchel.
  Fact 1.8: The Wild Women of Chastity Gulch was executive produced by Aaron Spelling.
  Fact 1.9: The Wild Women of Chastity Gulch premiered on ABC on October 31, 1982.
  Fact 1.10: The Wild Women of Chastity Gulch was later syndicated to cable television for rebroadcast.
Sentence 2: Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels (1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed (1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
  Fact 2.0: Aaron Spelling was born on April 22, 1923.
  Fact 2.1: Aaron Spelling died on June 23, 2006.
  Fact 2.2: Aaron Spelling was an American film and television producer.
  Fact 2.3: Aaron Spelling's works include the TV program Charlie's Angels (1976–81).
  Fact 2.4: Aaron Spelling's works include the TV program The Love Boat (1977–86).
  Fact 2.5: Aaron Spelling's works include the TV program Hart to Hart (1979–84).
  Fact 2.6: Aaron Spelling's works include the TV program Dynasty (1981–89).
  Fact 2.7: Aaron Spelling's works include the TV program Beverly Hills, 90210 (1990–2000).
  Fact 2.8: Aaron Spelling's works include the TV program 7th Heaven (1996–2007).
  Fact 2.9: Aaron Spelling's works include the TV program Charmed (1998–2006).
  Fact 2.10: Aaron Spelling served as producer of Mod Squad (1968-1973).
  Fact 2.11: Aaron Spelling served as producer of The Rookies (1972-1976).
  Fact 2.12: Aaron Spelling served as producer of Sunset Beach (1997-1999).

Retrieved items:
<item 1>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 1>

<item 2>
The Goddess of Sagebrush Gulch
The Goddess of Sagebrush Gulch is a 1912 American short silent Western film directed by D. W. Griffith and starring Blanche Sweet.
</item 2>

<item 3>
Economic inequality
In many countries, there is a Gender pay gap in favor of males in the labor market. Several factors other than discrimination may contribute to this gap. On
average, women are more likely than men to consider factors other than pay when looking for work, and may be less willing to travel or relocate. Thomas Sowell,
in his book Knowledge and Decisions, claims that this difference is due to women not taking jobs due to marriage or pregnancy, but income studies show that that
does not explain the entire difference. A U.S. Census's report stated that in US once other factors are accounted for there is still a difference in earnings
between women and men. The income gap in other countries ranges from 53% in Botswana to -40% in Bahrain.
</item 3>

<item 4>
The Lord of the G-Strings: The Femaleship of the String
The Lord of the G-Strings: The Femaleship of the String is a 2003 American made for cable erotic film written and directed by Terry M. West. It is based on the
novel "The Lord of the Rings" by J. R. R. Tolkien.
</item 4>

<item 5>
Construction
In 2010 a salary survey revealed the differences in remuneration between different roles, sectors and locations in the construction and built environment
industry. The results showed that areas of particularly strong growth in the construction industry, such as the Middle East, yield higher average salaries than
in the UK for example. The average earning for a professional in the construction industry in the Middle East, across all sectors, job types and levels of
experience, is £42,090, compared to £26,719 in the UK. This trend is not necessarily due to the fact that more affluent roles are available, however, as
architects with 14 or more years experience working in the Middle East earn on average £43,389 per annum, compared to £40,000 in the UK. Some construction
workers in the US/Canada have made more than $100,000 annually, depending on their trade.
</item 5>

<item 6>
Household income in the United States
One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the
Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
</item 6>

<item 7>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 7>

<item 8>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 8>

<item 9>
Income in the United Kingdom
According to the OECD the average household net - adjusted disposable income per capita is $27,029 a year (in USD, ranked 14 / 36 OECD countries), the average
household net financial wealth per capita is estimated at $60,778 (in USD, ranked 8 / 36), and the average net - adjusted disposable income of the top 20% of
the population is an estimated $57,010 a year, whereas the bottom 20% live on an estimated $10,195 a year giving a ratio of 5.6 (in USD, ranked 25 / 36).
</item 9>

<item 10>
Wild Women
Wild Women is a 1918 American comedy western film directed by John Ford and featuring Harry Carey. The film is considered to be lost.
</item 10>
=== END ITEM id=182ba935e02c2cb8 ===

=== ITEM id=b5e25e1396b10a20 ===
Gold sentences and facts:
Sentence 0: The Battle of Palembang was a battle of the Pacific theatre of World War II. It occurred near Palembang, on Sumatra, on 13–15 February 1942. The Royal Dutch Shell oil refineries at nearby Pladju (or Pladjoe) were the major objectives for the Empire of Japan in the Pacific War, because of an oil embargo imposed on Japan by the United States, the Netherlands, and the United Kingdom. With the area's abundant fuel supply and airfield, Palembang offered significant potential as a military base to both the Allies and the Japanese.
  Fact 0.0: The Battle of Palembang was a battle of the Pacific theatre of World War II.
  Fact 0.1: The Battle of Palembang occurred near Palembang, on Sumatra, on 13–15 February 1942.
  Fact 0.2: The Royal Dutch Shell oil refineries at nearby Pladju (or Pladjoe) were the major objectives for the Empire of Japan in the Pacific War.
  Fact 0.3: The refineries were objectives because of an oil embargo imposed on Japan by the United States, the Netherlands, and the United Kingdom.
  Fact 0.4: Palembang had abundant fuel supply and an airfield.
  Fact 0.5: Palembang offered significant potential as a military base to both the Allies and the Japanese.
Sentence 1: Choo Hoey (朱晖, born 20 October 1934, Palembang, Sumatra) is a Singaporean musician and conductor. His father, Choo Seng, migrated from Chaozhou and his mother from Nanjing. He founded the Singapore Symphony Orchestra and was also its first resident conductor and music director.
  Fact 1.0: Choo Hoey (朱晖) was born on 20 October 1934 in Palembang, Sumatra.
  Fact 1.1: Choo Hoey is a Singaporean musician and conductor.
  Fact 1.2: Choo Hoey's father, Choo Seng, migrated from Chaozhou.
  Fact 1.3: Choo Hoey's mother migrated from Nanjing.
  Fact 1.4: Choo Hoey founded the Singapore Symphony Orchestra.
  Fact 1.5: Choo Hoey was the first resident conductor of the Singapore Symphony Orchestra.
  Fact 1.6: Choo Hoey was the first music director of the Singapore Symphony Orchestra.

Retrieved items:
<item 1>
Joe Ah Chan
Joe Ah Chan ("Chan Hock Joe") (1882–14 December 1959) was a New Zealand greengrocer, horticulturist and wine-maker. He was born in Guangdong Province, China on
1882.
</item 1>

<item 2>
Battle of Suwon Airfield
The Battle of Suwon Airfield was the first aerial battle of the Korean War occurring on June 27, 1950 over Kimpo Airfield and Suwon Airfield. The battle,
between aircraft of the United States and North Korea, ended in a victory for the US Air Force after nine of its aircraft successfully shot down seven North
Korean People's Air Force aircraft. It was the first direct engagement of the Air Battle of South Korea.
</item 2>

<item 3>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 3>

<item 4>
Battle of Baguio (1945)
The Battle of Baguio (Filipino: "Labanan sa Baguio" Ilocano: "Gubat ti Baguio") occurred between 21 February and 26 April 1945, and was part of the greater
Luzon campaign during the Allied liberation of the Philippines at the end of World War II. During the battle, American and Philippine forces recaptured the city
of Baguio on the island of Luzon from a Japanese occupation force. One of the last tank engagements of the Philippine campaign took place during the battle.
Baguio later became the scene of the final surrender of Japanese forces in the Philippines in September 1945.
</item 4>

<item 5>
Battle of the Chesapeake
The Battle of the Chesapeake, also known as the Battle of the Virginia Capes or simply the Battle of the Capes, was a crucial naval battle in the American
Revolutionary War that took place near the mouth of Chesapeake Bay on 5 September 1781. The combatants were a British fleet led by Rear Admiral Sir Thomas
Graves and a French fleet led by Rear Admiral Francois Joseph Paul, the Comte de Grasse. The battle was strategically decisive, in that it prevented the Royal
Navy from reinforcing or evacuating the forces of Lieutenant General Lord Cornwallis at Yorktown, Virginia. The French were able to achieve control of the sea
lanes against the British, allowing them to provide the Franco - American army with siege artillery and French reinforcements -- all of which proved decisive in
the Siege of Yorktown, effectively securing independence for the Thirteen Colonies.
</item 5>

<item 6>
Choo Hoey
Choo Hoey (朱晖, born 20 October 1934, Palembang, Sumatra) is a Singaporean musician and conductor. His father, Choo Seng, migrated from Chaozhou and his mother
from Nanjing. He founded the Singapore Symphony Orchestra and was also its first resident conductor and music director.
</item 6>

<item 7>
Battle of Porto Praya
The Battle of Porto Praya was a naval battle that took place during the American Revolutionary War on 16 April 1781 between a British squadron under Commodore
George Johnstone and a French squadron under the Bailli de Suffren.
</item 7>

<item 8>
Battle of Stoney Creek
Battle of Stoney Creek Part of the War of 1812 Battle of Stoney Creek as portrayed by C.W. Jefferys Date 6 June 1813 Location present day Stoney Creek, Ontario
Result British victory Belligerents United Kingdom United States Commanders and leaders John Vincent John Harvey John Chandler (WIA) (POW) William H. Winder
(POW) Strength 700 3,400 of which 1,328 engaged Casualties and losses 23 killed 136 wounded 52 captured 3 missing 16 killed 38 wounded 100 captured
</item 8>

<item 9>
Battle of Bunker Hill
Battle of Bunker Hill Part of the American Revolutionary War Death of General Warren at the Battle of Bunker Hill by John Trumbull Date June 17, 1775 Location
Charlestown, Massachusetts 42 ° 22 ′ 34.9 ''N 71 ° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Coordinates: 42 ° 22 ′ 34.9 ''N 71
° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Result Pyrrhic British victory Territorial changes British capture Charlestown
Peninsula Belligerents United Colonies Connecticut Massachusetts New Hampshire Rhode Island Great Britain Commanders and leaders William Prescott Israel Putnam
Joseph Warren † John Stark William Howe Thomas Gage Sir Robert Pigot James Abercrombie † Henry Clinton Samuel Graves John Pitcairn † Strength ~ 2,400 3,000 +
Casualties and losses 115 killed,
</item 9>

<item 10>
Battle of Contreras
The Battle of Contreras, also known as the Battle of Padierna, took place on 19–20 August 1847, in the final encounters of the Mexican–American War. In the
Battle of Churubusco, fighting continued the following day.
</item 10>
=== END ITEM id=b5e25e1396b10a20 ===

=== ITEM id=a072fa1002c78248 ===
Gold sentences and facts:
Sentence 0: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 0.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 0.1: The population of Forest Acres was 10,361 at the 2010 census.
  Fact 0.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 1: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 1.0: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 1.1: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 1.2: The cotton gin made short-staple cotton profitable.
  Fact 1.3: Short-staple cotton was more easily grown in the upland areas.
  Fact 1.4: Cotton quickly became South Carolina's major export commodity.
  Fact 1.5: The Piedmont region was developed into cotton plantations.
  Fact 1.6: The sea islands and Lowcountry were already devoted to cotton plantations.
  Fact 1.7: Slaves were the primary labor force within Charleston.
  Fact 1.8: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.
Sentence 2: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 2.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 2.1: WWNQ serves the Columbia, South Carolina market.
  Fact 2.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 2.3: WWNQ broadcasts a country music format branded as 94.3 The Dude.
Sentence 3: Mike Dow was born in South Carolina and was raised as a foster child. He had a troubled childhood. His father left his family when he was ten and his mother suffered from mental illness. As a consequence Mike became a ward of the state. Later at about the age of fourteen, he was taken in by his maternal grandfather, Henry Gainous.
  Fact 3.0: Mike Dow was born in South Carolina.
  Fact 3.1: Mike Dow was raised as a foster child.
  Fact 3.2: Mike Dow had a troubled childhood.
  Fact 3.3: Mike Dow's father left his family when Mike was ten.
  Fact 3.4: Mike Dow's mother suffered from mental illness.
  Fact 3.5: As a consequence, Mike Dow became a ward of the state.
  Fact 3.6: At about age fourteen, Mike Dow was taken in by his maternal grandfather, Henry Gainous.

Retrieved items:
<item 1>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 1>

<item 2>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 2>

<item 3>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 3>

<item 4>
Captain Mike Across America
Captain Mike Across America is a film written, directed and narrated by Michael Moore. It was filmed prior to the 2004 election, when the polling margin between
candidates George W. Bush and John Kerry could have tipped either way. It debuted at the Toronto International Film Festival on September 7 and 8, 2007. The
film was re-edited by Moore into "Slacker Uprising", which was released for free on the Internet on September 23, 2008.
</item 4>

<item 5>
Dow City, Iowa
Dow City is a city in Crawford County, Iowa, United States, along the Boyer River. The population was 510 at the 2010 census.
</item 5>

<item 6>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 6>

<item 7>
List of capitals in the United States
Washington, D.C. is the current federal capital city of the United States, as it has been since 1800. Each U.S. state has its own capital city, as do many of
its Insular areas. Historically, most states have not changed their capital city since becoming a state, but the capital cities of their respective preceding
colonies, territories, kingdoms, and republics typically changed multiple times. There have also been other governments within the current borders of the United
States with their own capitals, such as the Republic of Texas, Native American nations, and other unrecognized governments.
</item 7>

<item 8>
Bondary
Bondary is a village in the administrative district of Gmina Michałowo, within Białystok County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Belarus. It lies approximately south-east of Michałowo and south-east of the regional capital Białystok.
</item 8>

<item 9>
Minnesota State Capitol
The Minnesota State Capitol is the seat of government for the U.S. state of Minnesota, in its capital city of Saint Paul. It houses the Minnesota Senate,
Minnesota House of Representatives, the office of the Attorney General and the office of the Governor. The building also includes a chamber for the Minnesota
Supreme Court, although court activities usually take place in the neighboring Minnesota Judicial Center.
</item 9>

<item 10>
William B. Broydrick
William B. Broydrick (born October 30, 1948 in Boston, Massachusetts), was a member of the Wisconsin State Assembly, serving in the 16th Assembly District. He
graduated from Cornell University with a B.A. in Government in 1970 and attended Johns Hopkins University 1970-1971. Broydrick is married with one child.
</item 10>

<item 11>
Michael J. Barron
Michael J. Barron (born 1933) is the former chief judge of the Milwaukee County Circuit Court and a former member of the Wisconsin State Assembly.
</item 11>

<item 12>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2016, the city's estimated population was
304,442. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.52 million
residents.
</item 12>

<item 13>
Indiana
Indiana  (listen) is a U.S. state in the Midwestern and Great Lakes regions of North America. Indiana is the 38th-largest by area and the 17th-most populous of
the 50 United States. Its capital and largest city is Indianapolis. Indiana was admitted to the United States as the 19th U.S. state on December 11, 1816.
Indiana borders Lake Michigan to the northwest, Michigan to the north, Ohio to the east, Kentucky to the south and southeast, and Illinois to the west.
</item 13>

<item 14>
Michael P. McAuliffe
Michael P. McAuliffe (born December 7, 1963) is a former Republican member of the Illinois House of Representatives, representing the 20th district in
northwestern Chicago. He was first appointed in 1997, following the death of his father, Roger McAuliffe; between them, the McAuliffes represented northwestern
Chicago for 46 years. On June 17, 2019, McAuliffe resigned from the Illinois House of Representatives. He was the only Republican to represent a significant
portion of Chicago in the Illinois General Assembly. On June 29, 2019, Republican Bradley Stephens, the Mayor of Rosemont, was appointed to succeed McAuliffe.
</item 14>

<item 15>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 15>

<item 16>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2017, the city's estimated population was
309,180. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.6 million
residents.
</item 16>

<item 17>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 17>

<item 18>
Herbert Henry Dow High School
Herbert Henry Dow High School is a public high school located in Midland, Michigan. The school, a part of Midland Public Schools, is a National Blue Ribbon
School of Excellence and in 2008 was named one of the top 20 High Schools in Michigan in a study commissioned by US News & World Report.
</item 18>

<item 19>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 19>

<item 20>
Mike Dow
Mike Dow was born in South Carolina and was raised as a foster child. He had a troubled childhood. His father left his family when he was ten and his mother
suffered from mental illness. As a consequence Mike became a ward of the state. Later at about the age of fourteen, he was taken in by his maternal grandfather,
Henry Gainous.
</item 20>
=== END ITEM id=a072fa1002c78248 ===
