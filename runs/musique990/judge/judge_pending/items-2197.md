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

=== ITEM id=7475a8acd23db3a8 ===
Gold sentences and facts:
Sentence 0: Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
  Fact 0.0: Tracks include Tucson Raceway Park and Rillito Downs.
  Fact 0.1: Tucson Raceway Park hosts NASCAR-sanctioned auto racing events.
  Fact 0.2: Tucson Raceway Park is one of only two asphalt short tracks in Arizona.
  Fact 0.3: Rillito Downs is an in-town destination on weekends in January and February each year.
  Fact 0.4: Rillito Downs is a historic track.
  Fact 0.5: Rillito Downs held the first organized quarter horse races in the world.
  Fact 0.6: Rillito Downs still holds quarter horse races.
  Fact 0.7: The Rillito Downs racetrack is threatened by development.
  Fact 0.8: The Moltacqua racetrack was another historic horse racetrack.
  Fact 0.9: The Moltacqua racetrack was located on what is now Sabino Canyon Road and Vactor Ranch Trail.
  Fact 0.10: The Moltacqua racetrack no longer exists.
Sentence 1: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 1.0: Pima County Natural Resources, Parks and Recreation is an agency within Pima County, Arizona.
  Fact 1.1: Pima County Natural Resources, Parks and Recreation manages the natural resources of Pima County.
  Fact 1.2: Pima County Natural Resources, Parks and Recreation manages the parks of Pima County.
  Fact 1.3: Pima County Natural Resources, Parks and Recreation manages the recreation offerings of Pima County.
  Fact 1.4: Pima County includes Tucson, AZ.
Sentence 2: Helvetia is a populated place in Pima County, Arizona, that was settled in 1891 and abandoned in the early 1920s. Helvetia is an ancient name for Switzerland.
  Fact 2.0: Helvetia is a populated place in Pima County, Arizona.
  Fact 2.1: Helvetia was settled in 1891.
  Fact 2.2: Helvetia was abandoned in the early 1920s.
  Fact 2.3: Helvetia is an ancient name for Switzerland.

Retrieved items:
<item 1>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 1>

<item 2>
Sno*Drift
Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally
America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering
both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
</item 2>

<item 3>
Hadashville, Manitoba
Hadashville is a small community in eastern Manitoba, Canada. It is located about 100 kilometres east of Winnipeg on Highway 11, 2 miles north of the
Trans-Canada Highway. Hadashville is located in the Whitemouth River watershed north of the Sandilands Provincial Forest. Administratively, it is part of the
Rural Municipality of Reynolds. It has sandy soil, many farms, and is surrounded by the boreal forest. This Whitemouth River area is very close to the western
edge of the Canadian Shield, and just north of the United States border.
</item 3>

<item 4>
Pleasant Hill, Nevada County, Arkansas
Pleasant Hill is an unincorporated community in Nevada County, Arkansas, United States. Pleasant Hill is located on Arkansas Highway 19, north-northwest of
Prescott.
</item 4>

<item 5>
The Dukes of Hazzard (film)
After retrieving the General Lee before Rosco can, the Dukes go to Atlanta to visit a local university geology lab, meeting up with Katie - Lynn Johnson (Nikki
Griffin), a Hazzard county girl and the Dukes' love interest, and her Australian roommate Annette (Jacqui Maxwell). At the lab, they discover Boss Hogg's
intentions of turning the county into a strip coalmine. They are later arrested by Atlanta Police after running from campus police. Back in Hazzard, Daisy
learns, with the help of Sheriff Deputy Enos Strate (Michael Weston), that Billy Prickett has been hired by Boss Hogg to participate in the Rally as a ringer.
Boss Hogg then heads to Atlanta where he informs the Duke boys, in lock - up, that they are too late to stop him and reveals that the vote on Hogg's proposition
is at the same time as the rally, explaining Billy Prickett's involvement. During a transfer from detainment, Daisy helps the boys escape from the patrol car
and they speed home to try to inform the townsfolk, escaping Atlanta Police, and the Georgia State Patrol after Bo out - maneuvers the city cops.
</item 5>

<item 6>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 6>

<item 7>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 7>

<item 8>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 8>

<item 9>
Saint Helena
Sports played on the island include football, cricket, volleyball, tennis, golf, motocross, shooting sports and yachting. Saint Helena has sent teams to a
number of Commonwealth Games. Saint Helena is a member of the International Island Games Association. The Saint Helena cricket team made its debut in
international cricket in Division Three of the African region of the World Cricket League in 2011.
</item 9>

<item 10>
Devil's Courthouse
Devil's Courthouse is a mountain in the Appalachian Mountains of western North Carolina in the United States of America. The mountain is located at the Western
edge of the Pisgah National Forest about 10 miles (16 kilometers) northwest of Brevard and 28 miles (45 kilometers) southwest of Asheville. Located at milepost
422.4 (kilometer 679.8 km) of the Blue Ridge Parkway, the Devil's Courthouse has a moderate/strenuous trail climbing a half mile to its peak where panoramic
views can be seen.
</item 10>

<item 11>
Homewood, South Carolina
Homewood is a small unincorporated community in Horry County, South Carolina, United States, just north of Conway in the northeastern part of the state.
Homewood is located at the junction of South Carolina Highway 319 and U.S. Highway 701. There is an elementary school in the community. Many of the inhabitants
make a living from family farms, growing tobacco, corn, soybeans, and tomatoes.
</item 11>

<item 12>
Gold Hill, North Carolina
Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River
and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
</item 12>

<item 13>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 13>

<item 14>
Doe Hill, Virginia
Doe Hill is an unincorporated community in Highland County, Virginia, United States. Doe Hill is located southwest of the border with West Virginia on State
Route 654. Doe Hill has a post office with ZIP code 24433. The community was named for the great number of does that could be seen in the nearby hills in
earlier times.
</item 14>

<item 15>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 15>

<item 16>
Colonial Heights, Tennessee
Colonial Heights is a census-designated place (CDP) in Sullivan County, Tennessee, United States. The population was 6,934 at the 2010 census. It is part of the
Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area –
commonly known as the "Tri-Cities" region.
</item 16>

<item 17>
Tennessee
Stretching west from the Blue Ridge for approximately 55 miles (89 km) is the Ridge and Valley region, in which numerous tributaries join to form the Tennessee
River in the Tennessee Valley. This area of Tennessee is covered by fertile valleys separated by wooded ridges, such as Bays Mountain and Clinch Mountain. The
western section of the Tennessee Valley, where the depressions become broader and the ridges become lower, is called the Great Valley. In this valley are
numerous towns and two of the region's three urban areas, Knoxville, the 3rd largest city in the state, and Chattanooga, the 4th largest city in the state. The
third urban area, the Tri-Cities, comprising Bristol, Johnson City, and Kingsport and their environs, is located to the northeast of Knoxville.
</item 17>

<item 18>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 18>

<item 19>
Harrisburg, South Dakota
As of the census of 2010, there were 4,089 people, 1,423 households, and 1,133 families residing in the city. The population density was 1,648.8 inhabitants per
square mile (636.6/km2). There were 1,507 housing units at an average density of 607.7 per square mile (234.6/km2). The racial makeup of the city was 96.8%
White, 0.5% African American, 0.2% Native American, 0.3% Asian, 0.2% from other races, and 2.0% from two or more races. Hispanic or Latino of any race were 1.3%
of the population.
</item 19>

<item 20>
Hayneville, Alabama
Hayneville is a town in Lowndes County, Alabama, United States. At the 2010 census the population was 932, down from its record high of 1,177 in 2000. The city
is the county seat of Lowndes County. It is also part of the Montgomery Metropolitan Statistical Area. It initially incorporated in 1831, but lapsed, finally
reincorporating in 1967. Before 1970, the town appeared only twice on the U.S. Census: in 1850 and 1890. The 1850 estimate of 800 residents ranked it as the
largest town in the county at the time.
</item 20>

<item 21>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 21>

<item 22>
Vevay, Indiana
Vevay ( ) is a town located in Jefferson Township, Switzerland County, Indiana, United States, along the Ohio River. It is the county seat of Switzerland
County. The population was 1,683 at the 2010 census.
</item 22>

<item 23>
Pictou County Wellness Centre
Three hockey teams play in the Pictou County Wellness Centre. The teams are, the Pictou County Crushers of the Maritime Junior Hockey League, the Weeks Major
Midgets and the Scotsburn Major Bantam Crushers. The rinks also hosts the Banatam Memorial hockey tournament annually.
</item 23>

<item 24>
Richhill Township, Greene County, Pennsylvania
Richhill Township is a township in Greene County, Pennsylvania, United States. The population was 896 at the 2010 census, down from 1,062 at the 2000 census.
Ryerson Station State Park is a Pennsylvania state park on Duke Lake in the township.
</item 24>

<item 25>
Daytona International Speedway
On January 22, 2013, the track unveiled artist depictions of a renovated speedway. On July 5, 2013, ground was broken on the project that removed backstretch
seating and completely redevelop the frontstretch seating. The renovation to the speedway was constructed by Design - Builder Barton Malow Company in
partnership with Rossetti Architects. The project, named ``Daytona Rising '', was completed in January 2016, and cost US $400 million, placing emphasis on
improving fan experience with five expanded and redesigned fan entrances (called`` injectors''), as well as wider and more comfortable seating with more
restrooms and concession stands. After the renovations were completed, the track's grandstands include 101,000 permanent seats with the ability to increase
permanent seating to 125,000. The project was finished before the start of Speedweeks in 2016.
</item 25>

<item 26>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 26>

<item 27>
2008 World Sprint Speed Skating Championships
The 2008 World Sprint Speed Skating Championships were held in the Thialf arena in Heerenveen, Netherlands, on 19 and 20 January 2008. They were the 37th World
Championships.
</item 27>

<item 28>
Jeff Altenburg
Jeff Altenburg is a professional race car driver born in the USA. He has won sixteen national championships in both amateur and professional racing.
</item 28>

<item 29>
Glade Hill, Virginia
Glade Hill (also known as Gladehill) is an unincorporated community in Franklin County, Virginia, United States. Glade Hill is located on Virginia State Route
40 east of Rocky Mount. Glade Hill has a post office with ZIP code 24092, which opened on April 1, 1837.
</item 29>

<item 30>
Roush Fenway Racing
Roush Fenway Racing, originally Roush Racing, is an American professional stock car racing team that currently competes in the Monster Energy NASCAR Cup Series,
and the Xfinity Series. Once one of NASCAR's largest premier racing teams, Roush runs teams in the Monster Energy Cup Series, Xfinity Series, and formerly in
the Camping World Truck Series and ARCA Racing Series. In the NASCAR Cup Series, the team fields the No. 6 Ford Fusion full - time for Trevor Bayne, and the No.
17 Fusion full - time for Ricky Stenhouse Jr. In the Xfinity Series, the team currently fields the No. 16 Ford Mustang full - time for Ryan Reed, and the No. 60
Mustang part - time for Ty Majeski
</item 30>

<item 31>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 31>

<item 32>
Hillsboro, Wisconsin
Hillsboro is a city in Vernon County, Wisconsin, United States. The population was 1,417 at the 2010 census. The city is located within the Town of Hillsboro.
Hillsboro is known as the Czech Capital of Wisconsin.
</item 32>

<item 33>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 33>

<item 34>
Middle Valley, Tennessee
Middle Valley is a census-designated place (CDP) in Hamilton County, Tennessee, United States. The population was 12,684 at the 2010 census. It is part of the
Chattanooga, TN–GA Metropolitan Statistical Area.
</item 34>

<item 35>
Holley, New York
Holley is a village in the town of Murray in Orleans County, New York, United States. The population was 1,811 at the 2010 census. It is part of the Rochester
Metropolitan Statistical Area.
</item 35>

<item 36>
List of NASCAR Manufacturers' champions
In the 60 seasons the Championship has been awarded, only nine different manufacturers have won it. Chevrolet has been the most successful, with 39 titles. The
second most successful is Ford, with 15 titles.
</item 36>

<item 37>
Weber City, Virginia
Weber City is an incorporated town in Scott County, Virginia, United States. The population was 1,327 at the 2010 census. It is part of the Kingsport–Bristol
(TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as
the "Tri-Cities" region.
</item 37>

<item 38>
Holly Hill, Florida
Holly Hill is a city in Volusia County, Florida, United States. The population was 11,659 at the 2010 census. Holly Hill's city limits lie entirely on the
Florida mainland, unlike the larger cities on either side of it, Daytona Beach and Ormond Beach, which encompass both the mainland and the barrier island (beach
front) across the Halifax River.
</item 38>

<item 39>
Gravel Hill, Delaware
Gravel Hill is an unincorporated community in Sussex County, Delaware, United States. Gravel Hill is located at the intersection of U.S. Route 9/Delaware Route
404 and Delaware Route 30 east of Georgetown.
</item 39>

<item 40>
Barney Hall
Barney Hall (June 24, 1932January 26, 2016) was an American sports commentator for Motor Racing Network, formerly calling NASCAR races. Hall broadcast races for
over 50 years. Hall is considered as one of the best NASCAR commentators of all-time. MRN director David Hyatt stated, "Motor Racing Network is ‘The Voice of
NASCAR’ and Barney Hall is the voice of MRN."
</item 40>

<item 41>
RBC Heritage
The RBC Heritage, known for much of its history as the Heritage Classic or simply the Heritage, is a PGA Tour event in South Carolina, first played 49 years ago
in 1969. It is currently played in mid-April, the week after The Masters in Augusta, Georgia.
</item 41>

<item 42>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 42>

<item 43>
Swannanoa River
The Swannanoa River flows through the Swannanoa Valley of western North Carolina, and is a major tributary to the French Broad River. It begins at its
headwaters in Black Mountain, NC, however, it also has a major tributary near its headwaters: Flat Creek, which begins on the slopes of Mount Mitchell. The
Swannanoa River ends when it meets the French Broad at Biltmore Estate in Asheville. The river is 22 miles or 35 kilometers long, and it flows entirely within
the geographical boundaries of Buncombe County. It is a valuable resource to the county, providing drinking water to the Asheville metropolitan area, and
numerous recreational opportunities. In September 2004, massive rains from the remnants of Hurricane Frances and Hurricane Ivan caused the Swannanoa to flood,
causing major damage to the Biltmore Village section of Asheville, and to the other communities that it flows through.
</item 43>

<item 44>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 44>

<item 45>
Elmer George
Elmer George was married to Mari Hulman George, daughter of Tony Hulman, owner of the Indianapolis Motor Speedway. Elmer and Mari had three daughters and one
son, Tony George, founder of the Indy Racing League, and Ex-CEO of the Indianapolis Motor Speedway. Elmer had two children from a previous marriage, Joseph F.
George and Carolyn Coffey.
</item 45>

<item 46>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 46>

<item 47>
Nickelsville, Virginia
Nickelsville is a town in Scott County, Virginia, United States. The population was 383 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol
(VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the
"Tri-Cities" region.
</item 47>

<item 48>
Lake Helena
Lake Helena is a body of water along Prickly Pear Creek in the Helena Valley of Lewis and Clark County in southwestern Montana. It is in size and is above sea
level.
</item 48>

<item 49>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 49>

<item 50>
Helvetia, Arizona
Helvetia is a populated place in Pima County, Arizona, that was settled in 1891 and abandoned in the early 1920s. Helvetia is an ancient name for Switzerland.
</item 50>
=== END ITEM id=7475a8acd23db3a8 ===

=== ITEM id=1a66fdf409e08175 ===
Gold sentences and facts:
Sentence 0: In its early years of existence, the smooth jazz format was considered to be a form of AC, although it was mainly instrumental, and related a stronger resemblance to the soft AC-styled music. For many years, artists like George Benson, Kenny G and Dave Koz had crossover hits that were played on both smooth jazz and soft AC stations.
  Fact 0.0: In its early years of existence, the smooth jazz format was considered to be a form of AC.
  Fact 0.1: Smooth jazz was mainly instrumental.
  Fact 0.2: In its early years, smooth jazz related a stronger resemblance to soft AC-styled music.
  Fact 0.3: For many years, George Benson, Kenny G and Dave Koz had crossover hits.
  Fact 0.4: The crossover hits were played on both smooth jazz and soft AC stations.
Sentence 1: Hello Tomorrow is the ninth studio album by saxophone player Dave Koz. It was his first album released by Concord Records on October 19, 2010. Koz himself provided vocals on "This Guy's in Love with You". The album peaked at number 1 on Billboard Jazz Albums chart. on November 30, 2011, the album received a Nomination in 54th Grammy Awards for Best Pop Instrumental Album.
  Fact 1.0: Hello Tomorrow is the ninth studio album by saxophone player Dave Koz.
  Fact 1.1: Hello Tomorrow was Dave Koz's first album released by Concord Records.
  Fact 1.2: Hello Tomorrow was released by Concord Records on October 19, 2010.
  Fact 1.3: Dave Koz himself provided vocals on "This Guy's in Love with You" on Hello Tomorrow.
  Fact 1.4: Hello Tomorrow peaked at number 1 on the Billboard Jazz Albums chart.
  Fact 1.5: On November 30, 2011, Hello Tomorrow received a nomination in the 54th Grammy Awards.
  Fact 1.6: The Grammy nomination was for Best Pop Instrumental Album.

Retrieved items:
<item 1>
Seeds from the Underground
Seeds from the Underground is a studio album by Kenny Garrett. It was released on April 10, 2012, on Mack Avenue Records and received two Grammy nominations in
Best Jazz Instrumental Album and Best Improvised Jazz Solo categories, as well as a NAACP Image Award nomination in Outstanding Jazz Album category, a Soul
Train Award nomination in Best Traditional Jazz Artist/Group category, a Jazz Awards nomination for Alto Saxophonist of the Year and an Echo Award win in the
Saxophonist of the Year category.
</item 1>

<item 2>
Jazz Contemporary
Jazz Contemporary is an album by American jazz trumpeter Kenny Dorham featuring performances recorded in 1960 and released on the Time label. The album features
the recording debut of pianist Steve Kuhn.
</item 2>

<item 3>
Adult contemporary music
In its early years of existence, the smooth jazz format was considered to be a form of AC, although it was mainly instrumental, and related a stronger
resemblance to the soft AC-styled music. For many years, artists like George Benson, Kenny G and Dave Koz had crossover hits that were played on both smooth
jazz and soft AC stations.
</item 3>

<item 4>
Reese and the Smooth Ones
Reese and the Smooth Ones is a 1969 album by the Art Ensemble of Chicago recorded in Paris for the French BYG Actuel label. It features performances by Lester
Bowie, Joseph Jarman, Roscoe Mitchell and Malachi Favors Maghostut.
</item 4>

<item 5>
Saxophonic
Saxophonic is the seventh studio album by saxophone player Dave Koz. It was released by Capitol Records on October 7, 2003. The album peaked at number 2 on
Billboard Jazz Albums chart.
</item 5>

<item 6>
Adult contemporary music
While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout
this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become
successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with
country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
</item 6>

<item 7>
Adult contemporary music
Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and
the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned
WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as
Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground
listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully
monetize the format and provide the foundation for financial success enjoyed to this day
</item 7>

<item 8>
K. B. Blues
K. B. Blues is an album by guitarist Kenny Burrell recorded in 1957 and originally released on the Japanese Blue Note label in 1979. The tracks were reissued on
CD as part of "" but incorrectly identified as being recorded in 1956.
</item 8>

<item 9>
Groovin' with Golson
Groovin' with Golson is the sixth album by saxophonist Benny Golson featuring performances recorded in 1959 and originally released on the New Jazz label.
</item 9>

<item 10>
Hello Tomorrow (album)
Hello Tomorrow is the ninth studio album by saxophone player Dave Koz. It was his first album released by Concord Records on October 19, 2010. Koz himself
provided vocals on "This Guy's in Love with You". The album peaked at number 1 on Billboard Jazz Albums chart. on November 30, 2011, the album received a
Nomination in 54th Grammy Awards for Best Pop Instrumental Album.
</item 10>
=== END ITEM id=1a66fdf409e08175 ===

=== ITEM id=84461e0b9bae0568 ===
Gold sentences and facts:
Sentence 0: Pure BS is the fourth studio album by American country music artist Blake Shelton, released in 2007 on Warner Bros. Records Nashville. It produced the singles "Don't Make Me" and "The More I Drink". The album was re-released in 2008 with three bonus tracks, one of which — a cover of Michael Bublé's "Home" — was released as a single, becoming Shelton's fourth Number One country hit. Of the eleven tracks, Shelton co-wrote three. The album has been certified Gold by RIAA.
  Fact 0.0: Pure BS is the fourth studio album by American country music artist Blake Shelton.
  Fact 0.1: Pure BS was released in 2007 on Warner Bros. Records Nashville.
  Fact 0.2: Pure BS produced the singles "Don't Make Me" and "The More I Drink".
  Fact 0.3: Pure BS was re-released in 2008 with three bonus tracks.
  Fact 0.4: One of the bonus tracks, a cover of Michael Bublé's "Home", was released as a single.
  Fact 0.5: The cover of "Home" became Shelton's fourth Number One country hit.
  Fact 0.6: Of the eleven tracks on Pure BS, Shelton co-wrote three.
  Fact 0.7: Pure BS has been certified Gold by the RIAA.
Sentence 1: "Mama's Broken Heart" is a song recorded by American country music artist Miranda Lambert. It was released on January 14, 2013 as the fourth single from Lambert's album, "Four the Record" (2011). "Mama's Broken Heart" was written by Brandy Clark, Shane McAnally and Kacey Musgraves, and is about a woman losing control after a break-up and ignoring her mother's advice on dealing with such a situation.
  Fact 1.0: "Mama's Broken Heart" is a song recorded by American country music artist Miranda Lambert.
  Fact 1.1: "Mama's Broken Heart" was released on January 14, 2013.
  Fact 1.2: "Mama's Broken Heart" was the fourth single from Lambert's album "Four the Record" (2011).
  Fact 1.3: "Mama's Broken Heart" was written by Brandy Clark, Shane McAnally and Kacey Musgraves.
  Fact 1.4: "Mama's Broken Heart" is about a woman losing control after a break-up and ignoring her mother's advice on dealing with such a situation.
Sentence 2: Candy Coburn is an American national performing country music artist who has shared the stage with many notable artists, including Brooks and Dunn, Kellie Pickler, Montgomery Gentry, Blake Shelton, Miranda Lambert, Gary Allan, Josh Turner, Lady Antebellum and others. Scheduled to release her third album in 2010, Candy's most notable contribution to music so far has been her song, "Pink Warrior."
  Fact 2.0: Candy Coburn is an American national performing country music artist.
  Fact 2.1: Candy Coburn has shared the stage with many notable artists, including Brooks and Dunn, Kellie Pickler, Montgomery Gentry, Blake Shelton, Miranda Lambert, Gary Allan, Josh Turner, Lady Antebellum and others.
  Fact 2.2: Candy Coburn is scheduled to release her third album in 2010.
  Fact 2.3: Candy Coburn's most notable contribution to music so far has been her song "Pink Warrior."

Retrieved items:
<item 1>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 1>

<item 2>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 2>

<item 3>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 3>

<item 4>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 4>

<item 5>
Mama's Broken Heart
"Mama's Broken Heart" is a song recorded by American country music artist Miranda Lambert. It was released on January 14, 2013 as the fourth single from
Lambert's album, "Four the Record" (2011). "Mama's Broken Heart" was written by Brandy Clark, Shane McAnally and Kacey Musgraves, and is about a woman losing
control after a break-up and ignoring her mother's advice on dealing with such a situation.
</item 5>

<item 6>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 6>

<item 7>
Mama's Little Girl
"Mama's Little Girl" is a song by Paul McCartney that was taped in March 1972 during the "Red Rose Speedway" recording sessions.
</item 7>

<item 8>
What's in Our Heart
What's in Our Heart is an album by American country music artists George Jones and Melba Montgomery released in 1963 on United Artists Records.
</item 8>

<item 9>
My Heart (Lorrie Morgan album)
My Heart is the eighth studio album released by country music artist Lorrie Morgan. It features two chart singles: "Here I Go Again" (#72) and "Maybe Not
Tonight", a duet with Sammy Kershaw (#17). The latter song was also included on Kershaw's 1999 album "Maybe Not Tonight". The track "The Only Thing That Looks
Good on Me Is You" is a cover of a Bryan Adams song.
</item 9>

<item 10>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 10>
=== END ITEM id=84461e0b9bae0568 ===
