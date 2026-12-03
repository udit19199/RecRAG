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

=== ITEM id=7b446f9e9a1bc7b8 ===
Gold sentences and facts:
Sentence 0: Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post office closed and the town has been abandoned since.
  Fact 0.0: Allen, also known as Allen City, is a ghost town in Pima County in southern Arizona.
  Fact 0.1: Allen was founded fifty miles southeast of Ajo, c. 1880.
  Fact 0.2: By 1886, Allen's post office had closed.
  Fact 0.3: Allen has been abandoned since.
Sentence 1: Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
  Fact 1.0: Tucson Raceway Park and Rillito Downs are tracks.
  Fact 1.1: Tucson Raceway Park hosts NASCAR-sanctioned auto racing events.
  Fact 1.2: Tucson Raceway Park is one of only two asphalt short tracks in Arizona.
  Fact 1.3: Rillito Downs is an in-town destination on weekends in January and February each year.
  Fact 1.4: Rillito Downs held the first organized quarter horse races in the world.
  Fact 1.5: Quarter horses are still racing at Rillito Downs.
  Fact 1.6: The Rillito Downs racetrack is threatened by development.
  Fact 1.7: The Moltacqua racetrack was another historic horse racetrack.
  Fact 1.8: The Moltacqua racetrack was located on what is now Sabino Canyon Road and Vactor Ranch Trail.
  Fact 1.9: The Moltacqua racetrack no longer exists.
Sentence 2: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 2.0: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County.
  Fact 2.1: Pima County includes Tucson, AZ.

Retrieved items:
<item 1>
Dirt Road Anthem
``Dirt Road Anthem ''Single by Jason Aldean from the album My Kinda Party Released April 4, 2011 Format Digital download Recorded Genre Country rap Length 3: 50
Label Broken Bow Songwriter (s) Brantley Gilbert Colt Ford Producer (s) Michael Knox Jason Aldean singles chronology`` Do n't You Wanna Stay'' (2010) ``Dirt
Road Anthem ''(2011)`` Tattoos on This Town'' (2011) ``Do n't You Wanna Stay ''(2010)`` Dirt Road Anthem'' (2011) ``Tattoos on This Town ''(2011) Alternative
cover
</item 1>

<item 2>
The Dukes of Hazzard (film)
After retrieving the General Lee before Rosco can, the Dukes go to Atlanta to visit a local university geology lab, meeting up with Katie - Lynn Johnson (Nikki
Griffin), a Hazzard county girl and the Dukes' love interest, and her Australian roommate Annette (Jacqui Maxwell). At the lab, they discover Boss Hogg's
intentions of turning the county into a strip coalmine. They are later arrested by Atlanta Police after running from campus police. Back in Hazzard, Daisy
learns, with the help of Sheriff Deputy Enos Strate (Michael Weston), that Billy Prickett has been hired by Boss Hogg to participate in the Rally as a ringer.
Boss Hogg then heads to Atlanta where he informs the Duke boys, in lock - up, that they are too late to stop him and reveals that the vote on Hogg's proposition
is at the same time as the rally, explaining Billy Prickett's involvement. During a transfer from detainment, Daisy helps the boys escape from the patrol car
and they speed home to try to inform the townsfolk, escaping Atlanta Police, and the Georgia State Patrol after Bo out - maneuvers the city cops.
</item 2>

<item 3>
Fort Mitchell, Kentucky
Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States. The population was 8,207 at the 2010 census.
</item 3>

<item 4>
Quail, Texas
Quail is a rural small town and census-designated place in Collingsworth County, Texas, United States. The population was 19 at the 2010 census, down from 33 at
the 2000 census. The town has a post office, a general store, a small hotel and an income tax service.
</item 4>

<item 5>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 5>

<item 6>
Charlotte Douglas International Airport
Charlotte Douglas International Airport (IATA: CLT, ICAO: KCLT, FAA LID: CLT) is a joint civil - military public international airport located in Charlotte,
North Carolina, United States. Established in 1935 as Charlotte Municipal Airport, in 1954 the airport was renamed Douglas Municipal Airport after former
Charlotte mayor Ben Elbert Douglas Sr., who had overseen the airport's construction. The airport gained its current name in 1982 and, as of September 2017, it
is the second largest hub for American Airlines after Dallas / Fort Worth International Airport, with service to 161 domestic and international destinations. As
of 2016 it was the 11th busiest airport in the United States, ranked by passenger traffic and 6th by aircraft movements. It was also the 7th busiest airport in
the world ranked by aircraft movements However, Charlotte is the largest airport in the United States without any nonstop service to Asia, and it only ranks
19th by international passenger traffic. The airport serves as a major gateway to the Caribbean Islands. CLT covers 5,558 acres (2,249 ha) of land.
</item 6>

<item 7>
Decatur Mall
Decatur Mall (formerly Beltline Mall, River Oaks Center, and Colonial Mall Decatur) is a regional shopping mall located southwest of downtown Decatur, Alabama
on State Route 67. The mall is owned and managed by Hull Property Group. It is the only mall in the Decatur Metropolitan Area. Anchor stores include Belk and
Electronic Express. The mall also features a Chuck E. Cheese's.
</item 7>

<item 8>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 8>

<item 9>
Sno*Drift
Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally
America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering
both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
</item 9>

<item 10>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 10>

<item 11>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 11>

<item 12>
2007 UCI Road World Championships
The 2007 UCI Road World Championships took place in Stuttgart, Germany, between September 25 and September 30, 2007. The event consisted of a road race and a
time trial for men, women and men under 23. Italian Paolo Bettini and Swiss Fabian Cancellara both won their second world championships in a row in the elite
men's road race and time trial respectively.
</item 12>

<item 13>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 13>

<item 14>
Nolensville, Tennessee
Nolensville is a town in Williamson County, Tennessee. The population was 5,861 at the 2010 census. It was established in 1797 by William Nolen, a veteran of
the American Revolutionary War. Located in Middle Tennessee, it is about 22 miles southeast of Nashville, Tennessee. The town was re-incorporated in 1996.
</item 14>

<item 15>
Cleveland, North Carolina
Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
</item 15>

<item 16>
Green Township, Randolph County, Indiana
Green Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 957 and it contained 404 housing units.
</item 16>

<item 17>
2002 Brazilian Grand Prix
The 2002 Brazilian Grand Prix (formally the XXXI Grande Prêmio Marlboro do Brasil) was a Formula One motor race held on 31 March 2002 at the Autódromo José
Carlos Pace, São Paulo, Brazil. It was the third round of the 2002 Formula One season and the thirty-first Brazilian Grand Prix. The 71-lap race was won by
Ferrari driver Michael Schumacher after starting from the second position. Ralf Schumacher finished second for the Williams team with David Coulthard third in a
McLaren.
</item 17>

<item 18>
Pinellas County, Florida
Pinellas County is a county located in the state of Florida. As of the 2010 census, the population was 916,542. The county is part of the Tampa -- St.
Petersburg -- Clearwater, Florida Metropolitan Statistical Area. Clearwater is the county seat, and St. Petersburg is the largest city.
</item 18>

<item 19>
Clay Center, Kansas
As of the census of 2000, there were 4,564 people, 1,979 households, and 1,258 families residing in the city. The population density was 1,762.4 people per
square mile (680.4/km²). There were 2,191 housing units at an average density of 846.0 per square mile (326.6/km²). The racial makeup of the city was 97.98%
White, 0.64% African American, 0.33% Native American, 0.20% Asian, 0.07% from other races, and 0.79% from two or more races. Hispanic or Latino of any race were
0.53% of the population.
</item 19>

<item 20>
Ben Ali Stakes
The Ben Ali Stakes is an American race for thoroughbred horses run in the Spring of each year at Keeneland Race Course in Lexington, Kentucky. For 4-year-olds
and up, it is a Grade III event set at a distance of one mile and one eighth mile on the dirt. In its 87th running in 2017, it currently offers a purse of
$200,000.
</item 20>

<item 21>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 21>

<item 22>
Richmond Arena
It served as the site of basketball games for the Spiders from 1954 through 1971, and was a "regional" home of the Virginia Squires of the American Basketball
Association during their first year in the Commonwealth. It also served as the site of the Southern Conference men's basketball championship tournament from
1955 through 1963. In addition to basketball, the 5,152-seat arena also played host to numerous exhibitions, concerts and professional wrestling and boxing
events. The largest crowd to ever see an event in the building was 6,022 for a Harlem Globetrotters game in 1955.
</item 22>

<item 23>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 23>

<item 24>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 24>

<item 25>
Redan High School
Redan High School is a public secondary school of the DeKalb County School District located in unincorporated DeKalb County, Georgia, United States. The school
is south of the city of Stone Mountain.
</item 25>

<item 26>
List of NASCAR Manufacturers' champions
In the 60 seasons the Championship has been awarded, only nine different manufacturers have won it. Chevrolet has been the most successful, with 39 titles. The
second most successful is Ford, with 15 titles.
</item 26>

<item 27>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 27>

<item 28>
1984 PGA Championship
The 1984 PGA Championship was the 66th PGA Championship, held August 16–19 at Shoal Creek Golf and Country Club in Birmingham, Alabama. Lee Trevino shot four
rounds in the 60s to win his second PGA Championship and sixth and final major title, four strokes ahead of runners-up Gary Player and Lanny Wadkins.
</item 28>

<item 29>
Oklahoma City
Oklahoma City is the annual host of the Big 12 Baseball Tournament, the World Cup of Softball, and the annual NCAA Women's College World Series. The city has
held the 2005 NCAA Men's Basketball First and Second round and hosted the Big 12 Men's and Women's Basketball Tournaments in 2007 and 2009. The major
universities in the area – University of Oklahoma, Oklahoma City University, and Oklahoma State University – often schedule major basketball games and other
sporting events at Chesapeake Energy Arena and Chickasaw Bricktown Ballpark, although most home games are played at their campus stadiums.
</item 29>

<item 30>
Joe Wheeler State Park
Joe Wheeler State Park is a state-owned, public recreation area with resort features located on Wheeler Lake, an impoundment of the Tennessee River in northwest
Alabama. The state park contains of land in three separate parcels and adjoins the Tennessee Valley Authority's Wheeler Dam.
</item 30>

<item 31>
2015 Brazilian Grand Prix
The 2015 Brazilian Grand Prix (formally known as the Formula 1 Grande Prêmio Petrobras do Brasil 2015) was a Formula One motor race held at the Autódromo José
Carlos Pace in São Paulo, Brazil on 15 November 2015. It was the eighteenth race of the 2015 FIA Formula One World Championship, and marked the 44th running of
the Brazilian Grand Prix as a round of the World Championship since its inception in .
</item 31>

<item 32>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 32>

<item 33>
Barney Hall
Barney Hall (June 24, 1932January 26, 2016) was an American sports commentator for Motor Racing Network, formerly calling NASCAR races. Hall broadcast races for
over 50 years. Hall is considered as one of the best NASCAR commentators of all-time. MRN director David Hyatt stated, "Motor Racing Network is ‘The Voice of
NASCAR’ and Barney Hall is the voice of MRN."
</item 33>

<item 34>
Hayneville, Alabama
Hayneville is a town in Lowndes County, Alabama, United States. At the 2010 census the population was 932, down from its record high of 1,177 in 2000. The city
is the county seat of Lowndes County. It is also part of the Montgomery Metropolitan Statistical Area. It initially incorporated in 1831, but lapsed, finally
reincorporating in 1967. Before 1970, the town appeared only twice on the U.S. Census: in 1850 and 1890. The 1850 estimate of 800 residents ranked it as the
largest town in the county at the time.
</item 34>

<item 35>
New Albin, Iowa
New Albin is a city in Iowa Township, Allamakee County, Iowa, United States. It is the farthest northeast town in Iowa, located on the Mississippi River and the
Minnesota border. The population was 522 at the 2010 census.
</item 35>

<item 36>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 36>

<item 37>
Roaring Creek, North Carolina
Roaring Creek is an unincorporated community in Avery County, North Carolina, United States. The community was named after Roaring Creek, which flows in the
area. The community is located along US 19-E, between the communities of Frank and Plumtree.
</item 37>

<item 38>
Lake Ray Hubbard Transit Center
Lake Ray Hubbard Transit Center is a small bus-only station located on Duck Creek Dr. west of Broadway (Belt Line Rd.) in Garland, Texas (U.S.A.). It is owned
and operated by Dallas Area Rapid Transit, whose buses mostly serve Lake Ray Hubbard as well as South Garland Transit Center and Downtown Garland Station
</item 38>

<item 39>
North Abington Township, Lackawanna County, Pennsylvania
North Abington Township is a township in Lackawanna County, Pennsylvania, United States. It is located approximately north of Scranton, Pennsylvania, and is
located in the growing suburban area known as the "Abingtons". North Abington is also approximately north of Clarks Summit and borders Waverly Township and
Dalton Borough to the south, as well as Benton Township to the north. The population was 703 at the 2010 census.
</item 39>

<item 40>
Arlington, Texas
According to the U.S. Census Bureau's estimate, the city had a population of 396,394 in 2017, making it the second-largest city in the county (after Fort Worth)
and the third-largest in the metropolitan area. Arlington is the forty-eighth-most populous city in the United States, the seventh-most populous city in the
state of Texas, and the largest city in the state that is not a county seat.
</item 40>

<item 41>
Mount Olive, Bradley County, Arkansas
Mount Olive is an unincorporated community in Bradley County, Arkansas, United States. It is the location of (or is the nearest community to) Mt. Olive
Rosenwald School, which is located on Bradley Rd. 45 and is listed on the National Register of Historic Places.
</item 41>

<item 42>
Nickelsville, Virginia
Nickelsville is a town in Scott County, Virginia, United States. The population was 383 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol
(VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the
"Tri-Cities" region.
</item 42>

<item 43>
Stoney Creek Township, Randolph County, Indiana
Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
</item 43>

<item 44>
Jolly, Texas
Jolly is a city in Clay County, Texas, United States. It is part of the Wichita Falls, Texas Metropolitan Statistical Area. The population was 172 at the 2010
census.
</item 44>

<item 45>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 45>

<item 46>
Ward Township, Randolph County, Indiana
Ward Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 1,109 and it contained 495 housing units.
</item 46>

<item 47>
North Carolina
In Raleigh many tourists visit the Capital, African American Cultural Complex, Contemporary Art Museum of Raleigh, Gregg Museum of Art & Design at NCSU, Haywood
Hall House & Gardens, Marbles Kids Museum, North Carolina Museum of Art, North Carolina Museum of History, North Carolina Museum of Natural Sciences, North
Carolina Sports Hall of Fame, Raleigh City Museum, J. C. Raulston Arboretum, Joel Lane House, Mordecai House, Montfort Hall, and the Pope House Museum. The
Carolina Hurricanes NHL hockey team is also located in the city.
</item 47>

<item 48>
Alafaya, Florida
Alafaya is a census-designated place and unincorporated area in Orange County, Florida, United States. The population was 78,113 at the 2010 census. It is part
of the Orlando–Kissimmee–Sanford, Florida Metropolitan Statistical Area. It is most known for the Waterford Lakes Town Center, a commercial outlet with various
shops.
</item 48>

<item 49>
Allen, Arizona
Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post
office closed and the town has been abandoned since.
</item 49>

<item 50>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 50>

<item 51>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 51>

<item 52>
Tybouts Corner, Delaware
Tybouts Corner is an unincorporated populated place in New Castle County, Delaware, United States. It is located at the intersection of U.S. Route 13 and
Hamburg Road/Bear Tybouts Road just north of an interchange with Delaware Route 1 and an intersection with the northern terminus of Delaware Route 71. Tybouts
Corner is located at (39.62, -75.6421) and has an elevation of .
</item 52>

<item 53>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 53>

<item 54>
Frances E. Allen
Frances Elizabeth "Fran" Allen (born August 4, 1932) is an American computer scientist and pioneer in the field of optimizing compilers. Allen was the first
female IBM Fellow and in 2006 became the first woman to win the Turing Award. Her achievements include seminal work in compilers, program optimization, and
parallelization. Since 2002, she has been a Fellow Emerita from IBM.
</item 54>

<item 55>
Devil's Courthouse
Devil's Courthouse is a mountain in the Appalachian Mountains of western North Carolina in the United States of America. The mountain is located at the Western
edge of the Pisgah National Forest about 10 miles (16 kilometers) northwest of Brevard and 28 miles (45 kilometers) southwest of Asheville. Located at milepost
422.4 (kilometer 679.8 km) of the Blue Ridge Parkway, the Devil's Courthouse has a moderate/strenuous trail climbing a half mile to its peak where panoramic
views can be seen.
</item 55>

<item 56>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 56>

<item 57>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 57>

<item 58>
Glen, West Virginia
Glen is an unincorporated community in Clay County, West Virginia, United States. Glen is southwest of Clay. Glen has a post office with ZIP code 25088.
</item 58>

<item 59>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 59>

<item 60>
Karolyi Ranch
The USA Gymnastics National Team Training Center at Karolyi Ranch or simply Karolyi Ranch in unincorporated Walker County, Texas, southeast of Huntsville, was a
gymnastics camp facility which was the site of the main training center for the United States women's national gymnastics team, located 70 miles (110 km) north
of Houston within the Sam Houston National Forest. From 2001 to 2018, it was the USA Gymnastics' national training facility for women's artistic, trampoline,
and rhythmic gymnastics disciplines.
</item 60>

<item 61>
Michael Waltrip Racing
Michael Waltrip Racing Holdings LLC, doing business as Michael Waltrip Racing ("MWR"), was an American professional stock car racing team that last competed
full-time in the NASCAR Sprint Cup Series. The company was as a 50–50 partnership between Robert Kauffman, the founder and managing partner of Fortress
Investment Group, and two-time Daytona 500 winner Michael Waltrip, who first established the team in 1996 in the Busch Series (now Xfinity Series). The team was
the first full-time three-car team to field Toyota Camrys when Toyota entered the Sprint Cup racing fold in 2007, before being joined by Joe Gibbs Racing in
2008. MWR was also the last original Toyota team in the Sprint Cup Series to still be in operation, as Bill Davis Racing and Red Bull Racing Team have both
ceased operations.
</item 61>

<item 62>
Alamo, Tennessee
Alamo is a town in Crockett County, Tennessee. Its population was 2,461 at the time of the 2010 U.S. Census. Alamo, for historical reasons, is the county seat
of Crockett County (see Davy Crockett and the Alamo). Alamo is located in the central part of West Tennessee, about 30 miles from the Mississippi River.
</item 62>

<item 63>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 63>

<item 64>
Richmond, Virginia
The Richmond area also has two railroad stations served by Amtrak. Each station receives regular service from north of Richmond including Washington, D.C.,
Philadelphia, and New York. The suburban Staples Mill Road Station is located on a major north-south freight line and receives all service to and from all
points south including, Raleigh, Durham, Savannah, Newport News, Williamsburg and Florida. Richmond's only railway station located within the city limits, the
historic Main Street Station, was renovated in 2004. As of 2010, the station only receives trains headed to and from Newport News and Williamsburg due to track
layout. As a result, the Staples Mill Road station receives more trains and serves more passengers overall.
</item 64>

<item 65>
Stan Allen
Stan Allen is an American architect, theorist and former dean of Princeton University School of Architecture. He received a B.A. from Brown University, a
B.Arch. from Cooper Union and an M.Arch. from Princeton University. He has worked in the offices of Richard Meier and Rafael Moneo, and was formerly the
director, with landscape architect James Corner, of Field Operations. His practice, Stan Allen Architect, is based in New York City.
</item 65>

<item 66>
Mecklenburg County, North Carolina
Mecklenburg County is a county located on the border in the southwestern part of the state of North Carolina, in the United States. As of the 2010 census, the
population was 919,628. It increased to 1,034,070 as of the 2015 estimate, making it the most populous county in North Carolina and the first county in the
Carolinas to surpass 1 million in population. Its county seat and largest city is Charlotte.
</item 66>

<item 67>
Clay Center Township, Clay County, Kansas
Clay Center Township is a township in Clay County, Kansas, USA. As of the 2000 census, its population was 368.
</item 67>

<item 68>
Allandale (Toronto)
Allandale is a historic house in Toronto, Ontario, Canada. It was built by prominent brewer Enoch Turner in 1856 on Sherbourne Street just north of Dundas St..
When it was built this was the fringe of the town, and the house is rural in appearance with a style common to rural Ontario in this period. The house was named
after William Allan, who had owned the large Moss Park estate upon which the house was built.
</item 68>

<item 69>
Norfolk Assembly
Norfolk Assembly was a Ford manufacturing plant that opened on April 20, 1925 on the Elizabeth River, near downtown Norfolk, Virginia -- closing in 2007.
</item 69>

<item 70>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
</item 70>

<item 71>
Gold Hill, North Carolina
Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River
and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
</item 71>

<item 72>
Jeff Altenburg
Jeff Altenburg is a professional race car driver born in the USA. He has won sixteen national championships in both amateur and professional racing.
</item 72>

<item 73>
Panora, Iowa
As of the census of 2010, there were 1,124 people, 460 households, and 286 families residing in the city. The population density was 624.4 inhabitants per
square mile (241.1/km2). There were 522 housing units at an average density of 290.0 per square mile (112.0/km2). The racial makeup of the city was 98.5% White,
0.2% African American, 0.4% Asian, 0.1% from other races, and 0.9% from two or more races. Hispanic or Latino of any race were 1.4% of the population.
</item 73>

<item 74>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 74>

<item 75>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 75>

<item 76>
Clay Hill, Alabama
Clay Hill, also spelled Clayhill, is an unincorporated community in Marengo County, Alabama, United States. Clay Hill was established prior to the American
Civil War. It had a post office at one time, but it no longer exists.
</item 76>

<item 77>
Area code 404
Area code 404 of the North American Numbering Plan (NANP) identifies a numbering plan area (NPA) that covers Atlanta, Georgia and its closest suburbs, roughly
the area encircled by Interstate 285. It is an enclave area code, completely surrounded by area code 770, which serves most of Atlanta's suburbs. Both 404 and
770 are overlaid by area codes 678 and 470.
</item 77>

<item 78>
Richhill Township, Greene County, Pennsylvania
Richhill Township is a township in Greene County, Pennsylvania, United States. The population was 896 at the 2010 census, down from 1,062 at the 2000 census.
Ryerson Station State Park is a Pennsylvania state park on Duke Lake in the township.
</item 78>

<item 79>
Nanjing
As a major Chinese city, Nanjing is home to many professional sports teams. Jiangsu Sainty, the football club currently staying in Chinese Super League, is a
long-term tenant of Nanjing Olympic Sports Center. Jiangsu Nangang Basketball Club is a competitive team which has long been one of the major clubs fighting for
the title in China top level league, CBA. Jiangsu Volleyball men and women teams are also traditionally considered as at top level in China volleyball league.
</item 79>

<item 80>
North Point Mall
North Point Mall is a shopping mall, located in Alpharetta, Georgia (an affluent suburb of Atlanta). The mall opened on October 20, 1993 as one of the largest
shopping malls in the country. The mall was the second final property built by Homart Development Company. As of 2018, North Point Mall is one of Atlanta's most
popular malls.
</item 80>

<item 81>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 81>

<item 82>
Canyon, Texas
Canyon is a city in, and the county seat of, Randall County, Texas, United States. The population was 13,303 at the 2010 census. It is part of the Amarillo,
Texas, metropolitan statistical area. Canyon is the home of West Texas A&M University and Panhandle–Plains Historical Museum, and the world-famous outdoor
musical drama "Texas".
</item 82>

<item 83>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 83>

<item 84>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 84>

<item 85>
Rush Center, Kansas
Rush Center is a city in Rush County, Kansas, United States. As of the 2010 census, the city population was 170.
</item 85>

<item 86>
Mohamed Atta's Nissan
]A 2001 Nissan Altima, 1N4DL01D81C212547 is the VIN of a blue rental car belonging to Alamo Rent a Car, that was found in the Portland International Jetport
parking lot, following the September 11, 2001 attacks. It was issued a Massachusetts license plate 3335 VI.
</item 86>

<item 87>
Finley, Washington
Finley is a census-designated place (CDP) in Benton County, Washington, United States. The population was 6,012 at the 2010 census. It is located to the
southeast of the larger city of Kennewick.
</item 87>

<item 88>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 88>

<item 89>
Iron Bowl
For much of the 20th century, the game was played every year in Birmingham at Legion Field, with Alabama winning 34 games and Auburn 19. Four games were played
in Montgomery, Alabama, with each team winning two. Since 2000, the games have been played at Jordan -- Hare Stadium in Auburn every odd - numbered year and at
Bryant -- Denny Stadium in Tuscaloosa every even - numbered year. Auburn has a 9 -- 5 record in games played at Jordan -- Hare Stadium and a 7 -- 4 record in
games played in Tuscaloosa, with 5 of those wins coming at Bryant - Denny.
</item 89>

<item 90>
Anita, Iowa
Anita is a city in Cass County, Iowa, United States, platted in 1869 and incorporated in 1875. The population was 972 at the 2010 census. Lake Anita State Park
is located just outside the town.
</item 90>

<item 91>
Pleasant Hill, Nevada County, Arkansas
Pleasant Hill is an unincorporated community in Nevada County, Arkansas, United States. Pleasant Hill is located on Arkansas Highway 19, north-northwest of
Prescott.
</item 91>

<item 92>
National Register of Historic Places listings in Darlington County, South Carolina
This is intended to be a complete list of the properties and districts on the National Register of Historic Places in Darlington County, South Carolina, United
States. The locations of National Register properties and districts for which the latitude and longitude coordinates are included below, may be seen in a map.
</item 92>

<item 93>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 93>

<item 94>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 94>

<item 95>
Jackson Township, Randolph County, Indiana
Jackson Township is one of eleven townships in Randolph County, Indiana, United States. As of the 2010 census, its population was 619 and it contained 250
housing units.
</item 95>

<item 96>
Daytona International Speedway
On January 22, 2013, the track unveiled artist depictions of a renovated speedway. On July 5, 2013, ground was broken on the project that removed backstretch
seating and completely redevelop the frontstretch seating. The renovation to the speedway was constructed by Design - Builder Barton Malow Company in
partnership with Rossetti Architects. The project, named ``Daytona Rising '', was completed in January 2016, and cost US $400 million, placing emphasis on
improving fan experience with five expanded and redesigned fan entrances (called`` injectors''), as well as wider and more comfortable seating with more
restrooms and concession stands. After the renovations were completed, the track's grandstands include 101,000 permanent seats with the ability to increase
permanent seating to 125,000. The project was finished before the start of Speedweeks in 2016.
</item 96>

<item 97>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 97>

<item 98>
Roush Fenway Racing
Roush Fenway Racing, originally Roush Racing, is an American professional stock car racing team that currently competes in the Monster Energy NASCAR Cup Series,
and the Xfinity Series. Once one of NASCAR's largest premier racing teams, Roush runs teams in the Monster Energy Cup Series, Xfinity Series, and formerly in
the Camping World Truck Series and ARCA Racing Series. In the NASCAR Cup Series, the team fields the No. 6 Ford Fusion full - time for Trevor Bayne, and the No.
17 Fusion full - time for Ricky Stenhouse Jr. In the Xfinity Series, the team currently fields the No. 16 Ford Mustang full - time for Ryan Reed, and the No. 60
Mustang part - time for Ty Majeski
</item 98>

<item 99>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 99>

<item 100>
New Castle Northwest, Pennsylvania
New Castle Northwest is a census-designated place (CDP) in Lawrence County, Pennsylvania, United States. The population was 1,413 at the 2010 census.
</item 100>
=== END ITEM id=7b446f9e9a1bc7b8 ===
