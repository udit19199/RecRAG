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

=== ITEM id=d55e82aae862bf18 ===
Gold sentences and facts:
Sentence 0: Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
  Fact 0.0: Blair was born in Holley, New York.
  Fact 0.1: In 1839, Blair's family moved to LaSalle County, Illinois.
  Fact 0.2: In 1851, Blair encountered missionaries from the Latter Day Saint movement.
  Fact 0.3: On October 8, 1851, Blair was baptized by William Smith.
  Fact 0.4: William Smith was the younger brother of Joseph Smith.
  Fact 0.5: Joseph Smith was the founder of the Latter Day Saint movement.
Sentence 1: Holley is a village in the town of Murray in Orleans County, New York, United States. The population was 1,811 at the 2010 census. It is part of the Rochester Metropolitan Statistical Area.
  Fact 1.0: Holley is a village in the town of Murray in Orleans County, New York, United States.
  Fact 1.1: Holley's population was 1,811 at the 2010 census.
  Fact 1.2: Holley is part of the Rochester Metropolitan Statistical Area.

Retrieved items:
<item 1>
Bouvier Beale
Beale was born on February 13, 1922, in New York City, New York. He was the youngest son of Phelan Beale Sr. and his wife Edith Ewing Bouvier Beale (known as
"Big Edie"), daughter of his father's law partner, John Vernou Bouvier Jr. Beale grew up at Grey Gardens at 3 West End Road in the wealthy Georgica Pond
neighborhood in East Hampton on Long Island. Beale was known as "Buddy" to his friends and family. He attended Westminster School in Simsbury, Connecticut.
</item 1>

<item 2>
Blair Athol, New South Wales
Blair Athol is a suburb of Sydney, in the state of New South Wales, Australia. Blair Athol is located 57 kilometres south-west of the Sydney central business
district, in the local government area of the City of Campbelltown and is part of the Macarthur region.
</item 2>

<item 3>
William B. Broydrick
William B. Broydrick (born October 30, 1948 in Boston, Massachusetts), was a member of the Wisconsin State Assembly, serving in the 16th Assembly District. He
graduated from Cornell University with a B.A. in Government in 1970 and attended Johns Hopkins University 1970-1971. Broydrick is married with one child.
</item 3>

<item 4>
Margaret Blair Young
Margaret Blair Young (born 1955) is an American author, filmmaker, and writing instructor who taught for thirty years at Brigham Young University.
</item 4>

<item 5>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 5>

<item 6>
Mill Tract Farm
Mill Tract Farm, also known as the George Boone Homestead, is a historic house and farm complex located in Exeter Township, Berks County, Pennsylvania. The
original section of the house was built about 1750, with a western addition built about 1790 and rear additions completed between 1790 and 1820. It is a
two-story, five-bay, L-shaped fieldstone dwelling in the Georgian style. Also on the property are a -story, stone grist mill (c. 1728); early-19th-century,
-story, fieldstone tenant house; large, late-18th-century stone-and-frame barn; stone pig pen; and two-story, stone horse barn. The grist mill was purportedly
built by George Boone, III, grandfather of frontiersman Daniel Boone, who received the original land grant.
</item 6>

<item 7>
Lexington, Illinois
Lexington is a city in McLean County, Illinois, United States. The population was 2,060 at the 2010 census. There are two theories regarding the etymology of
the city name. One says it was named for the Battle of Lexington, where General Gridley's father fought. and the other that it was named for the home town of
James Brown, the town's co-founder.
</item 7>

<item 8>
John Blair Smith Todd
John Blair Smith Todd (April 4, 1814 – January 5, 1872) was a Delegate from Dakota Territory to the United States House of Representatives and a general in the
Union Army during the American Civil War.
</item 8>

<item 9>
Douglas Fairbairn
Born Douglas Behl in Elmira, New York, to Jean Melissa "Missy" (née Fairbairn) and Martin E. Behl. His father was born in Westphalen, Germany, and came to
America as a toddler. His mother was born in Huntsville, Ontario, Canada. His parents moved around a lot, married in Cleveland, Ohio in 1918, they lived in
Pennsylvania, New York, and New Jersey. His parents got a divorce when he was a child and he never saw his father again. (His father moved back to New York City
and later died in Santa Barbara, California in 1967.) His mother later remarried, to Wesley Hibbard Bunce, and they moved to Coconut Grove, Florida in 1938.
After going by Douglas Bunce for a time, although not officially, he legally changed his last name to his mother's maiden name in 1955.
</item 9>

<item 10>
Clay Hill, Alabama
Clay Hill, also spelled Clayhill, is an unincorporated community in Marengo County, Alabama, United States. Clay Hill was established prior to the American
Civil War. It had a post office at one time, but it no longer exists.
</item 10>

<item 11>
William H. Boyce
William Henry Boyce, (November 28, 1855 – February 6, 1942) was an American lawyer and politician from Georgetown, in Sussex County, Delaware, and later from
Dover, in Kent County, Delaware. He was a member of the Democratic Party, who served as Associate Justice of the Delaware Superior Court and U. S.
Representative from Delaware.
</item 11>

<item 12>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 12>

<item 13>
William W. Blair
Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint
movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
</item 13>

<item 14>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 14>

<item 15>
Belview, Virginia
Belview is a census-designated place in Montgomery County, Virginia, just southeast of Radford Army Ammunition Plant. The population as of the 2010 Census was
891.
</item 15>

<item 16>
Woodchuck Lodge
Woodchuck Lodge, also known as John Burroughs Memorial State Historic Site is in Roxbury in the western Catskills of Delaware County, New York, was a summertime
home of naturalist John Burroughs. He is buried here, at the foot of a rock on which he played as a child. From the gravesite one has a panoramic view of
mountains.
</item 16>

<item 17>
Benjamin C. Wilder House
The Benjamin C. Wilder House is an historic house at 1267 Main Street (Maine State Route 164) in Washburn, Maine. Built about 1852, it is a well-preserved
example of mid-19th century vernacular architecture in northern Aroostook County, built in the first decade after widespread settlement began of the area. The
house was listed on the National Register of Historic Places in 1987. It is now owned by the local Salmon Brook Historical Society and operated as a historic
house museum.
</item 17>

<item 18>
Michael J. Barron
Michael J. Barron (born 1933) is the former chief judge of the Milwaukee County Circuit Court and a former member of the Wisconsin State Assembly.
</item 18>

<item 19>
Blumenthal, Texas
Blumenthal is an unincorporated farming and ranching community on the Pedernales River in Gillespie County, in the U.S. state of Texas. It is located halfway
between Fredericksburg and Stonewall on U.S. Highway 290, approximately at the intersection of Jung Lane. The community was believed to have been settled about
1900, and reached its peak population of twenty-five in 1945.
</item 19>

<item 20>
John Trumbull Birthplace
The John Trumbull Birthplace, also known as the Governor Jonathan Trumbull House, is a historic house museum on the Lebanon Green in Lebanon, Connecticut. Built
in 1735 by Joseph Trumbull as a wedding present for his son Jonathan (1710-1785), the house was a center of political and military strategy during the American
Revolutionary War, when Jonathan Trumbull was Governor of Connecticut. It was also the birthplace of John Trumbull (1756-1843), an artist known for his
depictions of the war and its people. The house was designated a National Historic Landmark in 1965.
</item 20>
=== END ITEM id=d55e82aae862bf18 ===

=== ITEM id=38f532353bbe8f7b ===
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
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 1>

<item 2>
Jeff Altenburg
Jeff Altenburg is a professional race car driver born in the USA. He has won sixteen national championships in both amateur and professional racing.
</item 2>

<item 3>
Area code 404
Area code 404 of the North American Numbering Plan (NANP) identifies a numbering plan area (NPA) that covers Atlanta, Georgia and its closest suburbs, roughly
the area encircled by Interstate 285. It is an enclave area code, completely surrounded by area code 770, which serves most of Atlanta's suburbs. Both 404 and
770 are overlaid by area codes 678 and 470.
</item 3>

<item 4>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 4>

<item 5>
Ben Ali Stakes
The Ben Ali Stakes is an American race for thoroughbred horses run in the Spring of each year at Keeneland Race Course in Lexington, Kentucky. For 4-year-olds
and up, it is a Grade III event set at a distance of one mile and one eighth mile on the dirt. In its 87th running in 2017, it currently offers a purse of
$200,000.
</item 5>

<item 6>
Barney Hall
Barney Hall (June 24, 1932January 26, 2016) was an American sports commentator for Motor Racing Network, formerly calling NASCAR races. Hall broadcast races for
over 50 years. Hall is considered as one of the best NASCAR commentators of all-time. MRN director David Hyatt stated, "Motor Racing Network is ‘The Voice of
NASCAR’ and Barney Hall is the voice of MRN."
</item 6>

<item 7>
Sno*Drift
Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally
America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering
both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
</item 7>

<item 8>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 8>

<item 9>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 9>

<item 10>
Lake Ray Hubbard Transit Center
Lake Ray Hubbard Transit Center is a small bus-only station located on Duck Creek Dr. west of Broadway (Belt Line Rd.) in Garland, Texas (U.S.A.). It is owned
and operated by Dallas Area Rapid Transit, whose buses mostly serve Lake Ray Hubbard as well as South Garland Transit Center and Downtown Garland Station
</item 10>

<item 11>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 11>

<item 12>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 12>

<item 13>
List of NASCAR Manufacturers' champions
In the 60 seasons the Championship has been awarded, only nine different manufacturers have won it. Chevrolet has been the most successful, with 39 titles. The
second most successful is Ford, with 15 titles.
</item 13>

<item 14>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 14>

<item 15>
Hayneville, Alabama
Hayneville is a town in Lowndes County, Alabama, United States. At the 2010 census the population was 932, down from its record high of 1,177 in 2000. The city
is the county seat of Lowndes County. It is also part of the Montgomery Metropolitan Statistical Area. It initially incorporated in 1831, but lapsed, finally
reincorporating in 1967. Before 1970, the town appeared only twice on the U.S. Census: in 1850 and 1890. The 1850 estimate of 800 residents ranked it as the
largest town in the county at the time.
</item 15>

<item 16>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 16>

<item 17>
Roush Fenway Racing
Roush Fenway Racing, originally Roush Racing, is an American professional stock car racing team that currently competes in the Monster Energy NASCAR Cup Series,
and the Xfinity Series. Once one of NASCAR's largest premier racing teams, Roush runs teams in the Monster Energy Cup Series, Xfinity Series, and formerly in
the Camping World Truck Series and ARCA Racing Series. In the NASCAR Cup Series, the team fields the No. 6 Ford Fusion full - time for Trevor Bayne, and the No.
17 Fusion full - time for Ricky Stenhouse Jr. In the Xfinity Series, the team currently fields the No. 16 Ford Mustang full - time for Ryan Reed, and the No. 60
Mustang part - time for Ty Majeski
</item 17>

<item 18>
Allen, Arizona
Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post
office closed and the town has been abandoned since.
</item 18>

<item 19>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 19>

<item 20>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 20>
=== END ITEM id=38f532353bbe8f7b ===

=== ITEM id=e36ca14a175310b4 ===
Gold sentences and facts:
Sentence 0: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 0.0: Papa Roach is an American rock band.
  Fact 0.1: Papa Roach is from Vacaville, California.
  Fact 0.2: Papa Roach was formed in 1993.
  Fact 0.3: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix.
  Fact 0.4: The original lineup of Papa Roach included guitarist Jerry Horton.
  Fact 0.5: The original lineup of Papa Roach included drummer Dave Buckner.
  Fact 0.6: The original lineup of Papa Roach included bassist Will James.
  Fact 0.7: The original lineup of Papa Roach included trombonist Ben Luther.
Sentence 1: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 1.0: The city of San Diego had a population of 1,307,402 according to the 2010 census.
  Fact 1.1: The city of San Diego covers a land area of 372.1 square miles (963.7 km2).
  Fact 1.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 1.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 1.4: The urban area of San Diego is the third-largest urban area in California, after the Los Angeles and San Francisco metropolitan areas.
  Fact 1.5: The Los Angeles and San Francisco metropolitan areas, together with the Riverside–San Bernardino area, form metropolitan areas in California larger than the San Diego metropolitan area.
  Fact 1.6: Those California metropolitan areas had a total population of 3,095,313 at the 2010 census.
Sentence 2: Still Swingin' is a song by the American rock band Papa Roach released as the first single from their album "The Connection" on June 24, 2012. The single was well received by the fans for the return of the rap-style vocals of the band's early work. The track was produced by Tylias, an indie dubstep and hip-hop producer from the underground of the music scene. The embrace of this aggregate had polarized opinions, some calling it new and fresh to the songs and another calling it an aberration of their style and even the band, but mostly it was well received. A music video was released on August 30 as lead singer Jacoby Shaddix recovered from a vocal surgery.
  Fact 2.0: Still Swingin' is a song by the American rock band Papa Roach.
  Fact 2.1: Still Swingin' was released as the first single from Papa Roach's album "The Connection" on June 24, 2012.
  Fact 2.2: The single was well received by fans for the return of the rap-style vocals of the band's early work.
  Fact 2.3: The track was produced by Tylias.
  Fact 2.4: Tylias is an indie dubstep and hip-hop producer from the underground of the music scene.
  Fact 2.5: The embrace of this aggregate had polarized opinions.
  Fact 2.6: Some people called the aggregate new and fresh to the songs.
  Fact 2.7: Another person called the aggregate an aberration of the band's style and even of the band.
  Fact 2.8: Mostly, the aggregate was well received.
  Fact 2.9: A music video for Still Swingin' was released on August 30.
  Fact 2.10: The music video was released as lead singer Jacoby Shaddix recovered from a vocal surgery.
Sentence 3: Prince Alexander Golitzen (Golitsyn), (Moscow, February 28, 1908San Diego, July 26, 2005) was a Russian-born American production designer who oversaw art direction on more than 300 movies.
  Fact 3.0: Prince Alexander Golitzen (Golitsyn) was born in Moscow on February 28, 1908.
  Fact 3.1: Prince Alexander Golitzen died in San Diego on July 26, 2005.
  Fact 3.2: Prince Alexander Golitzen was a Russian-born American production designer.
  Fact 3.3: Prince Alexander Golitzen oversaw art direction on more than 300 movies.

Retrieved items:
<item 1>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 1>

<item 2>
Alexander Golitzen
Prince Alexander Golitzen (Golitsyn), (Moscow, February 28, 1908San Diego, July 26, 2005) was a Russian-born American production designer who oversaw art
direction on more than 300 movies.
</item 2>

<item 3>
Still Swingin'
Still Swingin' is a song by the American rock band Papa Roach released as the first single from their album "The Connection" on June 24, 2012. The single was
well received by the fans for the return of the rap-style vocals of the band's early work. The track was produced by Tylias, an indie dubstep and hip-hop
producer from the underground of the music scene. The embrace of this aggregate had polarized opinions, some calling it new and fresh to the songs and another
calling it an aberration of their style and even the band, but mostly it was well received. A music video was released on August 30 as lead singer Jacoby
Shaddix recovered from a vocal surgery.
</item 3>

<item 4>
Groovin' with Golson
Groovin' with Golson is the sixth album by saxophonist Benny Golson featuring performances recorded in 1959 and originally released on the New Jazz label.
</item 4>

<item 5>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 5>

<item 6>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 6>

<item 7>
African Guitar Summit
The nine musicians rehearsed and arranged for three days, sharing stories and experiences. On the fourth day the group debuted in a concert at CBC's Glenn Gould
Studio. The following three days were spent in CBC Studio 211 recording their self-titled CD. Everything was recorded live off the floor, in one or two takes.
</item 7>

<item 8>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 8>

<item 9>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 9>

<item 10>
Texas
Houston is the most populous city in Texas and the fourth largest in the U.S., while San Antonio is the second most populous in the state and seventh largest in
the U.S. Dallas -- Fort Worth and Greater Houston are the fourth and fifth largest metropolitan statistical areas in the country, respectively. Other major
cities include Austin, the second most populous state capital in the U.S., and El Paso. Texas is nicknamed ``The Lone Star State ''to signify its former status
as an independent republic, and as a reminder of the state's struggle for independence from Mexico. The`` Lone Star'' can be found on the Texas state flag and
on the Texan state seal. The origin of Texas's name is from the word ``Tejas, ''which means`` friends'' in the Caddo language.
</item 10>

<item 11>
Naked City (band)
Naked City was an avant-garde music group led by saxophonist and composer John Zorn. Active primarily in New York City from 1988 to 1993, Naked City was
initiated by Zorn as a "composition workshop" to test the limits of composition (and improvisation) in a traditional rock band lineup. Their music incorporated
elements of jazz, surf, progressive rock, classical, heavy metal, grindcore, country, punk rock, and other genres.
</item 11>

<item 12>
Vince Herman
Vince Herman is a guitarist and singer and songwriter best known for being one of the founding members of Leftover Salmon. Leftover Salmon started in 1989 as
somewhat of a melding of the Left Hand String Band and the Salmonheads, and became more and more popular over the sixteen years that followed. The band decided
to go their separate ways in 2005, but still play together (billed as Leftover Salmon) on occasion. Since the hiatus, Herman formed a new band named Great
American Taxi, who released their debut album in 2007. GAT toured extensively and garnered a following, with hijinx such as joining Peter Rowan on stage,
playing a Ficus tree for Moonalice. Often when finishing the first jam of the night he tells the crowd "I feel a hell of a lot more like I do now than I did a
few minutes ago". Vince toured with GAT until the Leftover Salmon tours called Vince away in 2013. Rumor has it you can find him playing in Oregon these days.
Great American Taxi is an ever evolving band with the likes of Todd Snider and Tim Carbone taking the stage since Vince's departure.
</item 12>

<item 13>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 13>

<item 14>
Seattle
Seattle is considered the home of grunge music, having produced artists such as Nirvana, Soundgarden, Alice in Chains, Pearl Jam, and Mudhoney, all of whom
reached international audiences in the early 1990s. The city is also home to such varied artists as avant-garde jazz musicians Bill Frisell and Wayne Horvitz,
hot jazz musician Glenn Crytzer, hip hop artists Sir Mix-a-Lot, Macklemore, Blue Scholars, and Shabazz Palaces, smooth jazz saxophonist Kenny G, classic rock
staples Heart and Queensrÿche, and alternative rock bands such as Foo Fighters, Harvey Danger, The Presidents of the United States of America, The Posies,
Modest Mouse, Band of Horses, Death Cab for Cutie, and Fleet Foxes. Rock musicians such as Jimi Hendrix, Duff McKagan, and Nikki Sixx spent their formative
years in Seattle.
</item 14>

<item 15>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 15>

<item 16>
Montana
Of Montana's 20 largest cities, Polson (15.7 percent), Havre (13.0 percent), Great Falls (5.0 percent), Billings (4.4 percent), and Anaconda (3.1 percent) had
the greatest percentage of Native American residents in 2010. Billings (4,619), Great Falls (2,942), Missoula (1,838), Havre (1,210), and Polson (706) have the
most Native Americans living there. The state's seven reservations include more than twelve distinct Native American ethnolinguistic groups.
</item 16>

<item 17>
Koerner, Ray & Glover
Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray
on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
</item 17>

<item 18>
Bowling Green, Missouri
As of the census of 2000, there were 3,260 people, 1,290 households, and 798 families residing in the city. The population density was 1,677.0 people per square
mile (648.8/km²). There were 1,420 housing units at an average density of 730.5 per square mile (282.6/km²). The racial makeup of the city was 90.64% White,
7.67% African American, 0.12% Native American, 0.18% Asian, 0.21% from other races, and 1.17% from two or more races. Hispanic or Latino of any race were 0.74%
of the population.
</item 18>

<item 19>
Bowling for Soup
Burney and Chandler soon formed the Folkadots, while Wiseman formed Gary & the Wiseman. Burney and Chandler, along with Morrill, also formed the band Slaw.
Around this time, Reddick formed the band Terminal Seasons. Not too long after, Jaret Reddick and Lance Morrill formed coolfork!, which Chris Burney later
joined. The band was in full swing by 1993, playing such venues as the Refuge. A few months later, after forming a band called Rubberneck, the group took the
name Bowling for Soup (inspired by Bowling for Dollars) in 1994, and the band was officially formed in Wichita Falls on June 4, 1994 by Jaret Reddick (lead
vocals, guitar), Chris Burney (guitar, backing vocals), Erik Chandler (bass, backing vocals, acoustic guitar), and Lance Morrill (drums, percussion, backing
vocals). Morrill left the band in 1998 (on good terms) and was replaced by friend Gary Wiseman of Gary and the Wisemen. The band's name was derived from a
comedy act by Steve Martin.
</item 19>

<item 20>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 20>
=== END ITEM id=e36ca14a175310b4 ===

=== ITEM id=e823e529f7ab7094 ===
Gold sentences and facts:
Sentence 0: Year Player Sacks Team 1982 Doug Martin * 11.5 Minnesota Vikings Mark Gastineau * 19.0 New York Jets 1984 Mark Gastineau * 22.0 New York Jets 1985 Richard Dent 17.0 Chicago Bears 1986 Lawrence Taylor 20.5 New York Giants Reggie White 21.0 Philadelphia Eagles Reggie White 18.0 Philadelphia Eagles Chris Doleman 21.0 Minnesota Vikings Derrick Thomas 20.0 Kansas City Chiefs 1991 Pat Swilling 17.0 New Orleans Saints Clyde Simmons 19.0 Philadelphia Eagles Neil Smith 15.0 Kansas City Chiefs Kevin Greene 14.0 Pittsburgh Steelers 1995 Bryce Paup 17.5 Buffalo Bills Kevin Greene 14.5 Carolina Panthers John Randle 15.5 Minnesota Vikings 1998 Michael Sinclair 16.5 Seattle Seahawks 1999 Kevin Carter 17.0 St. Louis Rams 2000 La'Roi Glover 17.0 New Orleans Saints Michael Strahan 22.5 New York Giants 2002 Jason Taylor 18.5 Miami Dolphins 2003 Michael Strahan 18.5 New York Giants Dwight Freeney 16.0 Indianapolis Colts 2005 Derrick Burgess 16.0 Oakland Raiders 2006 Shawne Merriman 17.0 San Diego Chargers 2007 Jared Allen 15.5 Kansas City Chiefs 2008 DeMarcus Ware 20.0 Dallas Cowboys 2009 Elvis Dumervil 17.0 Denver Broncos DeMarcus Ware 15.5 Dallas Cowboys 2011 Jared Allen 22.0 Minnesota Vikings 2012 J.J. Watt 20.5 Houston Texans 2013 Robert Mathis 19.5 Indianapolis Colts 2014 Justin Houston 22.0 Kansas City Chiefs 2015 J.J. Watt 17.5 Houston Texans 2016 Vic Beasley 15.5 Atlanta Falcons 2017 Chandler Jones 17.0 Arizona Cardinals
  Fact 0.0: In 1982, Doug Martin, marked with an asterisk, recorded 11.5 sacks for the Minnesota Vikings.
  Fact 0.1: In 1982, Mark Gastineau, marked with an asterisk, recorded 19.0 sacks for the New York Jets.
  Fact 0.2: In 1984, Mark Gastineau, marked with an asterisk, recorded 22.0 sacks for the New York Jets.
  Fact 0.3: In 1985, Richard Dent recorded 17.0 sacks for the Chicago Bears.
  Fact 0.4: In 1986, Lawrence Taylor recorded 20.5 sacks for the New York Giants.
  Fact 0.5: In 1986, Reggie White recorded 21.0 sacks for the Philadelphia Eagles.
  Fact 0.6: In 1986, Reggie White recorded 18.0 sacks for the Philadelphia Eagles.
  Fact 0.7: In 1986, Chris Doleman recorded 21.0 sacks for the Minnesota Vikings.
  Fact 0.8: In 1986, Derrick Thomas recorded 20.0 sacks for the Kansas City Chiefs.
  Fact 0.9: In 1991, Pat Swilling recorded 17.0 sacks for the New Orleans Saints.
  Fact 0.10: In 1991, Clyde Simmons recorded 19.0 sacks for the Philadelphia Eagles.
  Fact 0.11: In 1991, Neil Smith recorded 15.0 sacks for the Kansas City Chiefs.
  Fact 0.12: In 1991, Kevin Greene recorded 14.0 sacks for the Pittsburgh Steelers.
  Fact 0.13: In 1995, Bryce Paup recorded 17.5 sacks for the Buffalo Bills.
  Fact 0.14: In 1995, Kevin Greene recorded 14.5 sacks for the Carolina Panthers.
  Fact 0.15: In 1995, John Randle recorded 15.5 sacks for the Minnesota Vikings.
  Fact 0.16: In 1998, Michael Sinclair recorded 16.5 sacks for the Seattle Seahawks.
  Fact 0.17: In 1999, Kevin Carter recorded 17.0 sacks for the St. Louis Rams.
  Fact 0.18: In 2000, La'Roi Glover recorded 17.0 sacks for the New Orleans Saints.
  Fact 0.19: In 2000, Michael Strahan recorded 22.5 sacks for the New York Giants.
  Fact 0.20: In 2002, Jason Taylor recorded 18.5 sacks for the Miami Dolphins.
  Fact 0.21: In 2003, Michael Strahan recorded 18.5 sacks for the New York Giants.
  Fact 0.22: In 2003, Dwight Freeney recorded 16.0 sacks for the Indianapolis Colts.
  Fact 0.23: In 2005, Derrick Burgess recorded 16.0 sacks for the Oakland Raiders.
  Fact 0.24: In 2006, Shawne Merriman recorded 17.0 sacks for the San Diego Chargers.
  Fact 0.25: In 2007, Jared Allen recorded 15.5 sacks for the Kansas City Chiefs.
  Fact 0.26: In 2008, DeMarcus Ware recorded 20.0 sacks for the Dallas Cowboys.
  Fact 0.27: In 2009, Elvis Dumervil recorded 17.0 sacks for the Denver Broncos.
  Fact 0.28: In 2009, DeMarcus Ware recorded 15.5 sacks for the Dallas Cowboys.
  Fact 0.29: In 2011, Jared Allen recorded 22.0 sacks for the Minnesota Vikings.
  Fact 0.30: In 2012, J.J. Watt recorded 20.5 sacks for the Houston Texans.
  Fact 0.31: In 2013, Robert Mathis recorded 19.5 sacks for the Indianapolis Colts.
  Fact 0.32: In 2014, Justin Houston recorded 22.0 sacks for the Kansas City Chiefs.
  Fact 0.33: In 2015, J.J. Watt recorded 17.5 sacks for the Houston Texans.
  Fact 0.34: In 2016, Vic Beasley recorded 15.5 sacks for the Atlanta Falcons.
  Fact 0.35: In 2017, Chandler Jones recorded 17.0 sacks for the Arizona Cardinals.
Sentence 1: Chandler James Jones (born February 27, 1990) is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL). Jones was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft. He played college football at Syracuse. He is the younger brother of current UFC Light Heavyweight Champion Jon Jones and of former National Football League (NFL) player Arthur Jones.
  Fact 1.0: Chandler James Jones was born on February 27, 1990.
  Fact 1.1: Chandler James Jones is an American football outside linebacker.
  Fact 1.2: Chandler James Jones plays for the Arizona Cardinals of the National Football League (NFL).
  Fact 1.3: Chandler Jones was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft.
  Fact 1.4: Chandler Jones played college football at Syracuse.
  Fact 1.5: Chandler Jones is the younger brother of current UFC Light Heavyweight Champion Jon Jones.
  Fact 1.6: Chandler Jones is the younger brother of former National Football League (NFL) player Arthur Jones.

Retrieved items:
<item 1>
Buster Posey
308 Hits 1,160 Home runs 128 Runs batted in 594 Teams San Francisco Giants (2009 -- present) Career highlights and awards 5 × All - Star (2012, 2013, 2015 --
2017) 3 × World Series champion (2010, 2012, 2014) NL MVP (2012) NL Rookie of the Year (2010) 3 × Silver Slugger Award (2012, 2014, 2015) Gold Glove Award
(2016) NL Hank Aaron Award (2012) NL Comeback Player of the Year (2012) NL batting champion (2012) Golden Spikes Award (2008) Dick Howser Trophy (2008) Medals
(hide) Men's baseball Representing United States World Baseball Classic 2017 Los Angeles Team
</item 1>

<item 2>
Richard Tardits
Richard Tardits (born July 30, 1965), is a former American football linebacker for the New England Patriots of the National Football League, and a former rugby
player for the United States national rugby union team. He held the record for most sacks in a career at the University of Georgia, until surpassed by David
Pollack in 2004, and he was referred to as 'Le Sack' by fans because of his French birth.
</item 2>

<item 3>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Top seed Houston Rockets Top scorer James Harden (Houston) Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 3>

<item 4>
Philadelphia Eagles
The Philadelphia Eagles are a professional American football franchise based in Philadelphia, Pennsylvania. The Eagles compete in the National Football League
(NFL) as a member club of the league's National Football Conference (NFC) East division. They are Super Bowl champions, having won Super Bowl LII in 2018: their
first Super Bowl in franchise history, and their fourth NFL title overall, after winning the Championship Game in 1948, 1949, and 1960.
</item 4>

<item 5>
National Football League team captains
Players who have been named a team captain typically have a ``C ''patch on their jerseys. There is a standard design used by all teams participating in the
captaincy program. The patches are in team colors and are worn on the front left or right breast (depending on other patches, etc. worn by the specific team).
The number of stars filled in on the patch represents the number of consecutive years that player has been named captain by that team. If they've been named
captain for longer than four years, the`` C'' on the patch is gold. Some teams (e.g. Pittsburgh and New England) do not have this patch on their jerseys but
still designate captains. In the case of the Green Bay Packers, they would use weekly captains during the regular season, but would switch to assigning captains
whenever they qualify for the playoffs.
</item 5>

<item 6>
Ted Laurent
Ted Laurent (born January 1, 1988) is a Canadian football defensive lineman who is currently a member of the Hamilton Tiger-Cats of the Canadian Football
League. He was drafted in the second round in the 2011 CFL supplemental draft, costing the Edmonton Eskimos a second round draft choice in the 2012 CFL Draft.
He signed with the team on June 2, 2011. He played college football with the Ole Miss Rebels. He was awarded the Lew Hayman Trophy in 2014 for being the most
outstanding Canadian player in the East Division.
</item 6>

<item 7>
2017 Arena Football League season
The 2017 Arena Football League season is the 30th season in the history of the Arena Football League (AFL). Prior to the start of the season, the league
contracted to five teams. The 14 - game regular season began on April 7, 2017, when the two new teams, the Baltimore Brigade and the Washington Valor, faced off
in the Verizon Center, and ended on August 5, 2017, when the Tampa Bay Storm lost against the Philadelphia Soul.
</item 7>

<item 8>
Kevin Durant
Virginia) Montrose Christian School (Rockville, Maryland) College Texas (2006 -- 2007) NBA draft 2007 / Round: 1 / Pick: 2nd overall Selected by the Seattle
SuperSonics Playing career 2007 -- present Career history 2007 -- 2016 Seattle SuperSonics / Oklahoma City Thunder 2016 -- present Golden State Warriors Career
highlights and awards NBA champion (2017) NBA Finals MVP (2017) NBA Most Valuable Player (2014) 9 × NBA All - Star (2010 -- 2018) NBA All - Star Game MVP (2012)
5 × All - NBA First Team (2010 -- 2014) 2 × All - NBA Second Team (2016, 2017) 4 × NBA scoring champion (2010 -- 2012, 2014) NBA Rookie of the Year (2008) NBA
Rookie Challenge MVP (2009) 50 -- 40 -- 90 club (2013) Consensus National College Player of the Year (2007) Consensus first - team All - American (2007) Big 12
Player of the Year (2007) No.
</item 8>

<item 9>
Chandler Jones
Chandler James Jones (born February 27, 1990) is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL). Jones
was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft. He played college football at Syracuse. He is the younger brother of
current UFC Light Heavyweight Champion Jon Jones and of former National Football League (NFL) player Arthur Jones.
</item 9>

<item 10>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 10>

<item 11>
Kobe Bryant
5 × NBA champion (2000 -- 2002, 2009, 2010) 2 × NBA Finals MVP (2009, 2010) NBA Most Valuable Player (2008) 18 × NBA All - Star (1998, 2000 -- 2016) 4 × NBA All
- Star Game MVP (2002, 2007, 2009, 2011) 11 × All - NBA First Team (2002 -- 2004, 2006 -- 2013) 2 × All - NBA Second Team (2000, 2001) 2 × All - NBA Third Team
(1999, 2005) 9 × NBA All - Defensive First Team (2000, 2003, 2004, 2006 -- 2011) 3 × NBA All - Defensive Second Team (2001, 2002, 2012) 2 × NBA scoring champion
(2006, 2007) NBA Slam Dunk Contest champion (1997) NBA All - Rookie Second Team (1997) Naismith Prep Player of the Year (1996)
</item 11>

<item 12>
Tom Brady
Brady has been honored with four Super Bowl MVP awards (Super Bowl XXXVI, XXXVIII, XLIX, and LI), the most ever by a single player, has won two league MVP
awards (2007 and 2010), has been selected to 12 Pro Bowls, and has led his team to more division titles (14) than any other quarterback in NFL history. As of
the end of the 2016 season, Brady is fourth all - time in career passing yards, fourth in career touchdown passes, and third in career passer rating. His career
postseason record is 25 -- 9, winning more playoff games than any other quarterback, and he has appeared in more playoff games than any player at any position.
Brady has never had a losing season as a starting quarterback in the NFL. His combined regular - season and postseason wins are also the most of any quarterback
in NFL history. Because of his accomplishments and accolades, many analysts and sportswriters consider Brady to be among the greatest quarterbacks of all time.
Due to his late draft selection, Brady is considered to be the biggest ``steal ''in the history of the NFL Draft.
</item 12>

<item 13>
Jeff Yorga
Jeff Yorga (born October 31, 1981 in Moose Jaw, Saskatchewan) was a Canadian Football League offensive lineman for the Toronto Argonauts. He was signed as a
free agent by the Argonauts on February 21, 2006. Prior to joining the Argonauts, Yorga played for the University of Regina Rams and the Regina Thunder.
</item 13>

<item 14>
Clay Matthews Jr.
He was also the oldest player to record a sack at 40 years, 282 days. Matthews was one of the first players to negotiate a large contract going into the NFL.
</item 14>

<item 15>
Adam Timmerman
He played for the Green Bay Packers and St. Louis Rams between 1995 and 2006. A Second-team All-Pro selection in 2001, Timmerman went to four Super Bowls in his
career, winning Super Bowl XXXI with the Packers and Super Bowl XXXIV with the Rams.
</item 15>

<item 16>
Al Michaels (American football)
After attending Ohio State University, he joined the Akron Pros of the National Football League, and played a total of 14 games for the team in the 1923 and
1924 seasons, earning first-team All-Pro honors in 1923. In 1925, he played for the Cleveland Bulldogs, appearing in all 14 of the team's contests. The
following year, Michaels joined the Cleveland Panthers of the new American Football League and appeared in all five games the team played before folding.
</item 16>

<item 17>
Erik Jensen (American football)
Erik Jensen (born October 11, 1980 in Appleton, Wisconsin) is a former American football tight end of the National Football League. He was drafted by the St.
Louis Rams in the seventh round of the 2004 NFL Draft. He played college football at Iowa. Jensen was also a member of the San Francisco 49ers, Pittsburgh
Steelers, Dallas Cowboys and Cincinnati Bengals.
</item 17>

<item 18>
Green Bay Packers
The Green Bay Packers is a professional American football team based in Green Bay, Wisconsin. The Packers compete in the National Football League (NFL) as a
member club of the league's National Football Conference (NFC) North division. It is the third - oldest franchise in the NFL, dating back to 1919, and is the
only non-profit, community - owned major league professional sports team based in the United States. Home games have been played at Lambeau Field since 1957.
</item 18>

<item 19>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Cleveland Cavaliers Position Small forward League NBA (1984 - 12 - 30) December 30, 1984 (age 33) Akron,
Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron, Ohio)
NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland Cavaliers
2010 -- 2014 Miami Heat 2014 -- present Cleveland Cavaliers Career highlights and awards 3 × NBA champion (2012, 2013, 2016) 3 × NBA Finals MVP (2012, 2013,
2016) 4 × NBA Most Valuable Player (2009, 2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008,
</item 19>

<item 20>
Clay Matthews Jr.
Matthews was drafted by the Browns out of the University of Southern California with the 12th pick in the first round of the 1978 NFL Draft. Clay was a four -
time Pro Bowler for Cleveland and was a cornerstone of the defense for well over a decade. In 1984, Clay recorded 12.0 sacks. He was present at the infamous
Browns playoff losses known as Red Right 88, The Drive, and The Fumble, that kept some very good teams from appearing in a Super Bowl. One of his most memorable
moments as a Brown was in a playoff game against the Bills on January 6, 1990. Jim Kelly and the high flying Bills offense came to Cleveland for a memorable
shootout. With only seconds left in the 4th quarter and clinging to a 34 - 30 lead, Matthews intercepted a Kelly pass on the Brown's two yard line to seal a
Cleveland victory. After the 1993 season, Clay became an Atlanta Falcon. In 1995 at the age of 39, Matthews started all 16 games for the Falcons.
</item 20>

<item 21>
Jon Hand
Jon Thomas Hand (born November 13, 1963) is a former professional American football player who was selected by the Indianapolis Colts in the 1st round (4th
overall) of the 1986 NFL Draft. A 6' 6", . defensive end from the University of Alabama, Hand played in nine NFL seasons, all with the Colts. During his playing
days in Indianapolis, he started 110 of 121 career games. Was named to Pro Football Weekly's All-Rookie Team and led the team in sacks three times in 1988,
1989, and 1991. In 1989 Jon was 7th in the AFC in sacks with 10 and in 1988 he led his team with 5 sacks.
</item 21>

<item 22>
2,000-yard club
MVP OPOY HOF Retired Ref 1973 O.J. Simpson Buffalo Bills 14 332 2,003 12 6.0 143.1 7 Yes Yes 1985 Yes 1984 Eric Dickerson Los Angeles Rams 16 379 2,105 14 5.6
131.6 14 No No 1999 Yes 1997 Barry Sanders Detroit Lions 16 335 2,053 11 6.1 128.3 Yes Yes Yes 1998 Terrell Davis Denver Broncos 16 392 2,008 21 5.1 125.5 Yes
Yes 2017 Yes 5 2003 Jamal Lewis Baltimore Ravens 16 387 2,066 14 5.3 129.1 8 No Yes No Yes 6 2009 Chris Johnson Tennessee Titans 16 358 2,006 14 5.6 125.4 No
Yes N / E No 7 2012 Adrian Peterson Minnesota Vikings 16 348 2,097 12 6.0 131.1 Yes Yes N / E No
</item 22>

<item 23>
NBA Defensive Player of the Year Award
Since its inception, the award has been given to 21 different players. Dikembe Mutombo and Ben Wallace have each won the award a record four times. Dwight
Howard is the only player to ever win the award in three consecutive seasons. Sidney Moncrief, Mark Eaton, Dennis Rodman, Hakeem Olajuwon, Alonzo Mourning, and
Kawhi Leonard have each won it twice. The most recent award recipient is Draymond Green of the Golden State Warriors.
</item 23>

<item 24>
Yao Ming
Yao was pressured to enter the NBA draft in 1999 by Li Yaomin, the deputy general manager of the Shanghai Sharks. Li also influenced Yao to sign a contract for
Evergreen Sports Inc. to serve as his agent. The agreement entitled Evergreen to 33% of Yao's earnings, but the contract was later determined to be invalid.When
Yao decided to enter the 2002 NBA draft, a group of advisers was formed that came to be known as "Team Yao". The team consisted of Yao's negotiator, Erik Zhang;
his NBA agent, Bill Duffy; his Chinese agent, Lu Hao; University of Chicago economics professor John Huizinga; and the vice president for marketing at BDA
Sports Management, Bill Sanders. Yao was widely predicted to be picked number one overall. However, some teams were concerned about Yao's NBA eligibility
because of uncertainty over whether the CBA would let Yao play in the United States.Shortly after Wang Zhizhi refused to return to China to play for the
national team and was subsequently banned from playing for China, the CBA stipulated that Yao would have to return to play for the national team.
</item 24>

<item 25>
Daniel Tupou
Daniel Tupou (born 17 June 1991) is a professional rugby league footballer who plays on the for the Sydney Roosters in the NRL. An Australian and Tongan
international, New South Wales State of Origin, City Origin and Prime Minister's XIII representative, he won the 2013 and 2018 NRL Premierships with the
Roosters.
</item 25>

<item 26>
Mr. Irrelevant
Mr. Irrelevant is the title bestowed each year upon the last pick of the annual National Football League draft. Although the NFL Draft dates back to 1936, the
first person to officially be given the ``Mr. Irrelevant ''title was Kelvin Kirk, pick number 487 of the 1976 draft. The current Mr. Irrelevant is Trey Quinn,
former wide receiver for the SMU Mustangs football team, who was picked 256th by the Washington Redskins in the 2018 draft.
</item 26>

<item 27>
Darrent Williams
Darrent Demarcus Williams (September 27, 1982 – January 1, 2007) was an American football player for the Denver Broncos of the National Football League. After
attending high school in Fort Worth, Texas, Williams played football at Oklahoma State University. He was a second-round draft pick by the Broncos in 2005.
Williams was killed in a drive-by shooting the day after he finished his second season with the Broncos.
</item 27>

<item 28>
2017 NFL season
The 2017 regular season's 256 games will be played over a 17 - week schedule which began on September 7. Each of the league's 32 teams plays a 16 - game
schedule, with one bye week for each team. The slate also features games on Monday nights. There are games played on Thursday, including the National Football
League Kickoff game in prime time on September 7 and games on Thanksgiving Day. The regular season will conclude with a full slate of 16 games on Sunday,
December 31, all of which will be intra -- division matchups, as it has been since 2010.
</item 28>

<item 29>
Kobe Bryant
Kobe Bean Bryant (born August 23, 1978) is an American retired professional basketball player and businessman. He played his entire 20 - year career with the
Los Angeles Lakers of the National Basketball Association (NBA). He entered the NBA directly from high school and won five NBA championships with the Lakers.
Bryant is an 18 - time All - Star, 15 - time member of the All - NBA Team, and 12 - time member of the All - Defensive team. He led the NBA in scoring during
two seasons, and ranks third on the league's all - time regular season scoring and fourth on the all - time postseason scoring list. He holds the NBA record for
the most seasons playing with one franchise for an entire career, and is widely regarded as one of the greatest basketball players of all time. Bryant is the
first guard in NBA history to play for at least 20 seasons.
</item 29>

<item 30>
Ben Roethlisberger
Roethlisberger earned the AP NFL Offensive Rookie of the Year Award in 2004 and his first Pro Bowl selection in 2007. He became the youngest Super Bowl -
winning quarterback in NFL history, leading the Steelers, in only his second professional season, to a 21 -- 10 victory over the Seattle Seahawks in Super Bowl
XL at the age of 23. Roethlisberger led the Steelers to a second Super Bowl title in four seasons as they defeated the Arizona Cardinals in Super Bowl XLIII, 27
-- 23, after completing a game - winning touchdown pass to Santonio Holmes with 35 seconds left in the game. He appeared in his third Super Bowl in Super Bowl
XLV, but the team would fall by a score of 31 - 25 to the Green Bay Packers.
</item 30>

<item 31>
Bob Schmitz
Robert Joseph Schmitz (September 10, 1938 – June 8, 2004) was an American football linebacker who played professionally in the National Football League for the
Pittsburgh Steelers. Schmitz graduated from New Holstein High School in New Holstein, Wisconsin. He then went on to initially attend college at University of
Wisconsin–Madison, then at Montana State University where he earned a Bachelor's degree in Business Administration.
</item 31>

<item 32>
List of National Football League annual sacks leaders
Louis Rams 2000 La'Roi Glover 17.0 New Orleans Saints Michael Strahan 22.5 New York Giants 2002 Jason Taylor 18.5 Miami Dolphins 2003 Michael Strahan 18.5 New
York Giants Dwight Freeney 16.0 Indianapolis Colts 2005 Derrick Burgess 16.0 Oakland Raiders 2006 Shawne Merriman 17.0 San Diego Chargers 2007 Jared Allen 15.5
Kansas City Chiefs 2008 DeMarcus Ware 20.0 Dallas Cowboys 2009 Elvis Dumervil 17.0 Denver Broncos DeMarcus Ware 15.5 Dallas Cowboys 2011 Jared Allen 22.0
Minnesota Vikings 2012 J.J. Watt 20.5 Houston Texans 2013 Robert Mathis 19.5 Indianapolis Colts 2014 Justin Houston 22.0 Kansas City Chiefs 2015 J.J. Watt 17.5
Houston Texans 2016 Vic Beasley 15.5 Atlanta Falcons 2017 Chandler Jones 17.0 Arizona Cardinals
</item 32>

<item 33>
2018 NFL season
The 2018 NFL season is the 99th season of the National Football League (NFL). The season began on September 6, 2018 with the NFL Kickoff Game with the defending
Super Bowl LII champion Philadelphia Eagles defeating the Atlanta Falcons 18 -- 12. The season will conclude with Super Bowl LIII, the league's championship
game, on February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 33>

<item 34>
Seattle Seahawks
The Seahawks have won 10 division titles and three conference championships. They are the only team to have played in both the AFC and NFC Championship Games.
They have appeared in three Super Bowls: losing 21 -- 10 to the Pittsburgh Steelers in Super Bowl XL, defeating the Denver Broncos 43 -- 8 for their first
championship in Super Bowl XLVIII, and losing 28 -- 24 to the New England Patriots in Super Bowl XLIX.
</item 34>

<item 35>
Jim Ricca
James Emanuel "Big Jim" Ricca (October 8, 1927 – February 11, 2007) was a professional American football defensive tackle and guard for six seasons in the
National Football League for the Washington Redskins, Philadelphia Eagles and Detroit Lions.
</item 35>

<item 36>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Los Angeles Lakers Position Small forward / Guard League NBA (1984 - 12 - 30) December 30, 1984 (age 33)
Akron, Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron,
Ohio) NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland
Cavaliers 2010 -- 2014 Miami Heat 2014 -- 2018 Cleveland Cavaliers 2018 -- present Los Angeles Lakers Career highlights and awards 3 × NBA champion (2012, 2013,
2016) 3 × NBA Finals MVP (2012, 2013, 2016) 4 × NBA Most Valuable Player (2009, 2010, 2012,
</item 36>

<item 37>
2,000-yard club
List of players with 2,000 or more rushing yards in a season No. Season Player Team Games Att. Yds. TDs Y / A Y / G Fumb. MVP OPOY HOF Retired Ref 1973 O.J.
</item 37>

<item 38>
Dorian Smith
Undrafted after two years at Oregon State University, Smith spent three weeks on the Winnipeg Blue Bombers' practice roster in 2008. On February 27, 2009, Smith
signed as a free agent with the Blue Bombers and played 36 games for the blue and gold. He recorded 8 sacks in his rookie season in 2009 and was the Bombers in
2010 when they led the CFL in sacks.
</item 38>

<item 39>
Sinead Farrelly
Sinead Louise Farrelly (born November 16, 1989) is a retired American professional soccer midfielder. She previously played for Boston Breakers of the National
Women's Soccer League. In 2011, she played for the Philadelphia Independence of the WPS and was a member of the United States U-23 women's national soccer team.
She was selected by the Philadelphia Independence as the No. 2 overall pick in the 2011 WPS Draft from University of Virginia. She was a Hermann Trophy
semifinalist in 2009.
</item 39>

<item 40>
LeBron James
LeBron Raymone James Sr. (/ ləˈbrɒn /; born December 30, 1984) is an American professional basketball player for the Los Angeles Lakers of the National
Basketball Association (NBA). Often considered the best basketball player in the world and regarded by some as the greatest player of all time, James' NBA
accomplishments are extensive and include four NBA Most Valuable Player Awards, three NBA Finals MVP Awards, two Olympic gold medals, three All - Star Game MVP
awards, and an NBA scoring title. He is the all - time NBA playoffs scoring leader and has amassed fourteen NBA All - Star Game appearances, twelve All - NBA
First Team designations, and five All - Defensive First Team honors.
</item 40>

<item 41>
Johnson Bademosi
Johnson Bademosi (born July 23, 1990) is an American football cornerback and special teamer for the Houston Texans of the National Football League (NFL). He was
signed by the Cleveland Browns as an undrafted free agent in 2012. He was a member of the football, rugby, and track and field teams at Gonzaga College High
School and went on to play college football for Stanford University.
</item 41>

<item 42>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 42>

<item 43>
Will Sherman
Will Sherman (October 20, 1927 – October 11, 1997) was an American football defensive back who played with the National Football League's Los Angeles Rams from
1954 to 1960.
</item 43>

<item 44>
Victor Oladipo
Despite an injury-riddled 2018–19 season, including a season-ending injury in January 2019, Oladipo was named an Eastern Conference reserve for the second year
in a row.
</item 44>

<item 45>
Bryan Payton
Bryan Payton (born August 2, 1986 in West Covina, California) is a professional Canadian football linebacker most recently for the Toronto Argonauts of the
Canadian Football League. He signed as a free agent with the Argonauts on May 16, 2012. Payton was a member of the 100th Grey Cup winning team. He also played
college football for the Oregon State Beavers.
</item 45>

<item 46>
Patrick Mahomes
Patrick Lavon Mahomes II (born September 17, 1995) is an American football quarterback for the Kansas City Chiefs of the National Football League (NFL). He
played college football at Texas Tech, and was drafted by the Chiefs with the tenth overall pick in the 2017 NFL Draft. Mahomes is the son of former MLB pitcher
Pat Mahomes.
</item 46>

<item 47>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 47>

<item 48>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 48>

<item 49>
Jeremy Staat
Jeremy Ray Staat (born October 10, 1976) is a former American football defensive end who played for the Pittsburgh Steelers from 1998 and the St. Louis Rams for
two games in 2003. He also played for the Los Angeles Avengers arena football team. He is a United States Marine, and has served in Iraq.
</item 49>

<item 50>
List of National Football League annual sacks leaders
Year Player Sacks Team 1982 Doug Martin * 11.5 Minnesota Vikings Mark Gastineau * 19.0 New York Jets 1984 Mark Gastineau * 22.0 New York Jets 1985 Richard Dent
17.0 Chicago Bears 1986 Lawrence Taylor 20.5 New York Giants Reggie White 21.0 Philadelphia Eagles Reggie White 18.0 Philadelphia Eagles Chris Doleman 21.0
Minnesota Vikings Derrick Thomas 20.0 Kansas City Chiefs 1991 Pat Swilling 17.0 New Orleans Saints Clyde Simmons 19.0 Philadelphia Eagles Neil Smith 15.0 Kansas
City Chiefs Kevin Greene 14.0 Pittsburgh Steelers 1995 Bryce Paup 17.5 Buffalo Bills Kevin Greene 14.5 Carolina Panthers John Randle 15.5 Minnesota Vikings 1998
Michael Sinclair 16.5 Seattle Seahawks 1999 Kevin Carter 17.0 St.
</item 50>
=== END ITEM id=e823e529f7ab7094 ===
