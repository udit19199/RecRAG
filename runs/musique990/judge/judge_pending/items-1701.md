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

=== ITEM id=d6d59cdaea33b67c ===
Gold sentences and facts:
Sentence 0: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 0.0: Sno*Drift is a rally racing event held annually in Montmorency County, Michigan.
  Fact 0.1: Sno*Drift has headquarters in Atlanta, Michigan.
  Fact 0.2: Sno*Drift is currently the first Rally America National Rally Championship event of the season.
  Fact 0.3: Sno*Drift is currently organized into three distinct rallies.
  Fact 0.4: One of the three Sno*Drift rallies is the national championship event covering both days of rallying.
  Fact 0.5: Two regional rally events each cover one of the two days of rallying.
  Fact 0.6: Competitors may be entered in any or all of the Sno*Drift events simultaneously.
Sentence 1: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 1.0: The largest municipality by population in Georgia is Atlanta, with 420,003 residents.
  Fact 1.1: The smallest municipality by population in Georgia is Edge Hill, with 24 residents.
  Fact 1.2: The largest municipality by land area in Georgia is Augusta.
  Fact 1.3: Augusta is a consolidated city-county.
  Fact 1.4: Augusta spans 302.47 sq mi (783.4 km).
  Fact 1.5: Edge Hill and Santa Claus are tied for the smallest municipality by land area in Georgia.
  Fact 1.6: Edge Hill covers 0.18 sq mi (0.47 km).
  Fact 1.7: Santa Claus covers 0.18 sq mi (0.47 km).
Sentence 2: WSFN (790 AM) is a sports radio station in Brunswick, Georgia. WSFN programming is simulcast on WFNS 1350 AM and W279BC 103.7 FM. Southern Media Interactive LLC also owns WSEG at Savannah and WFNS at Blackshear.
  Fact 2.0: WSFN (790 AM) is a sports radio station in Brunswick, Georgia.
  Fact 2.1: WSFN programming is simulcast on WFNS 1350 AM.
  Fact 2.2: WSFN programming is simulcast on W279BC 103.7 FM.
  Fact 2.3: Southern Media Interactive LLC also owns WSEG at Savannah.
  Fact 2.4: Southern Media Interactive LLC also owns WFNS at Blackshear.
Sentence 3: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 3.0: Alpena Power Company is a public utility company.
  Fact 3.1: Alpena Power Company provides electricity to most of Alpena County, Michigan.
  Fact 3.2: Alpena Power Company provides electricity to southeastern Presque Isle County.
  Fact 3.3: Alpena Power Company provides electricity to the village of Hillman, in Montmorency County.
  Fact 3.4: The headquarters of Alpena Power Company are located in Alpena, Michigan.
  Fact 3.5: Alpena Power Company was founded in 1881.
  Fact 3.6: Alpena Power Company was founded by George N. Fletcher.

Retrieved items:
<item 1>
Finley, Washington
Finley is a census-designated place (CDP) in Benton County, Washington, United States. The population was 6,012 at the 2010 census. It is located to the
southeast of the larger city of Kennewick.
</item 1>

<item 2>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 2>

<item 3>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 3>

<item 4>
WGLF
WGLF (104.1 FM) is a classic hits radio station in the Tallahassee, Florida, market owned by Cumulus Licensing LLC. Its studios are located in the westside of
Tallahassee and its transmitter is based east of the city near Lloyd, Florida.
</item 4>

<item 5>
Wheatland, California
Wheatland is the second-largest city by population in Yuba County, California, United States. The population was 3,456 at the 2010 census, up from 2,275 at the
2000 census. Wheatland is located southeast of Marysville.
</item 5>

<item 6>
WCCO-TV
WCCO-TV, virtual channel 4 (UHF digital channel 32), is a CBS owned-and-operated television station, licensed to Minneapolis, Minnesota, United States and
serving the Twin Cities television market. The station is owned by the CBS Television Stations subsidiary of CBS Corporation. WCCO-TV's studios are located on
South 11th Street along Nicollet Mall in downtown Minneapolis, and its transmitter is located at the Telefarm complex in Shoreview, Minnesota.
</item 6>

<item 7>
WWNQ
WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station
broadcasts a country music format branded as 94.3 The Dude.
</item 7>

<item 8>
WRMN
WRMN (1410 AM) is an American radio station licensed to serve the community of Elgin, Illinois. The station's broadcast license is held by Elgin Community
Broadcasting LLC.
</item 8>

<item 9>
WNWZ
WNWZ (1410 AM, "Magic 104.9") is a radio station broadcasting an urban adult contemporary format, licensed to Grand Rapids, Michigan.
</item 9>

<item 10>
New Castle Northwest, Pennsylvania
New Castle Northwest is a census-designated place (CDP) in Lawrence County, Pennsylvania, United States. The population was 1,413 at the 2010 census.
</item 10>

<item 11>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 11>

<item 12>
Fort Davis, Texas
Fort Davis has the highest elevation above sea level of any county seat in Texas; the elevation is 5,050 feet.
</item 12>

<item 13>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 13>

<item 14>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 14>

<item 15>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 15>

<item 16>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 16>

<item 17>
Wellington High School (Texas)
Wellington High School is a public high school located in the city of Wellington, Texas, in Collingsworth County, United States and classified as a 2A school by
the UIL. It is a part of the Wellington Independent School District located in south central Collingsworth County. In 2015, the school was rated "Met Standard"
by the Texas Education Agency.
</item 17>

<item 18>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 18>

<item 19>
WPFM
WPFM "K-Love" is a commercial radio station located in Panama City, Florida, licensed to broadcast on 107.9 FM. WPFM is owned and operated by Educational Media
Foundation and formerly aired a Rhythmic Top 40 music format branded as "Hot 107.9".
</item 19>

<item 20>
Florida
Florida i/ˈflɒrɪdə/ (Spanish for "flowery land") is a state located in the southeastern region of the United States. The state is bordered to the west by the
Gulf of Mexico, to the north by Alabama and Georgia, to the east by the Atlantic Ocean, and to the south by the Straits of Florida and the sovereign state of
Cuba. Florida is the 22nd most extensive, the 3rd most populous, and the 8th most densely populated of the United States. Jacksonville is the most populous city
in Florida, and the largest city by area in the contiguous United States. The Miami metropolitan area is the eighth-largest metropolitan area in the United
States. Tallahassee is the state capital.
</item 20>

<item 21>
College Place, Washington
College Place is a city in Walla Walla County, Washington, United States next to Walla Walla, Washington. The population was 8,765 at the time of the 2010
census.
</item 21>

<item 22>
Forest Acres, South Carolina
Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South
Carolina, Metropolitan Statistical Area.
</item 22>

<item 23>
WSFN
WSFN (790 AM) is a sports radio station in Brunswick, Georgia. WSFN programming is simulcast on WFNS 1350 AM and W279BC 103.7 FM. Southern Media Interactive LLC
also owns WSEG at Savannah and WFNS at Blackshear.
</item 23>

<item 24>
WMOP
WMOP is a commercial radio station in Ocala, Florida, broadcasting to the Gainesville-Ocala, Florida area on 900 AM. WMOP is the FOX Sports Radio affiliate for
Ocala; additionally, it produces local content which is also broadcast on Gainesville station WGGG, owned by the same company and co-marketed together with WMOP
as "Florida Sports Talk Radio". WMOP originally signed on in 1953. The current sports format began in 1996.
</item 24>

<item 25>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 25>

<item 26>
Charleston, South Carolina
The Charleston-North Charleston-Summerville Metropolitan Statistical Area consists of three counties: Charleston, Berkeley, and Dorchester. As of the 2013 U.S.
Census, the metropolitan statistical area had a total population of 712,239 people. North Charleston is the second-largest city in the Charleston-North
Charleston-Summerville Metropolitan Statistical Area and ranks as the third-largest city in the state; Mount Pleasant and Summerville are the next-largest
cities. These cities combined with other incorporated and unincorporated areas along with the city of Charleston form the Charleston-North Charleston Urban Area
with a population of 548,404 as of 2010. The metropolitan statistical area also includes a separate and much smaller urban area within Berkeley County, Moncks
Corner (with a 2000 population of 9,123).
</item 26>

<item 27>
WHRZ-LP
WHRZ-LP (104.1 FM) also known as The Z, is a non-commercial low-power FM radio station located in Spartanburg, South Carolina. The station is licensed by the
FCC to broadcast with an ERP of 47 watts (.047 kW).
</item 27>

<item 28>
Weston, Dunn County, Wisconsin
Weston is a town in Dunn County, Wisconsin, United States. The population was 630 at the 2000 census. The unincorporated communities of Comfort and Weston are
located in the town. The unincorporated community of Hatchville is also located partially in the town.
</item 28>

<item 29>
Pinellas County, Florida
Pinellas County is a county located in the state of Florida. As of the 2010 census, the population was 916,542. The county is part of the Tampa -- St.
Petersburg -- Clearwater, Florida Metropolitan Statistical Area. Clearwater is the county seat, and St. Petersburg is the largest city.
</item 29>

<item 30>
Winchester, Illinois
Winchester is a city in and the county seat of Scott County, Illinois, United States. The population was 1,650 at the 2000 census. Winchester is part of the
Jacksonville Micropolitan Statistical Area.
</item 30>

<item 31>
WRVF
WRVF (101.5 FM, "101.5 The River") is an American adult contemporary music formatted radio station in Toledo, Ohio, owned by iHeartMedia, Inc. (formerly Clear
Channel Communications). The station boasts a signal that covers most of northwestern Ohio and southeastern Michigan and can be heard well in parts of the
Detroit area. The station is audible as far north as Sterling Heights, Michigan, as far east as Sandusky, Ohio, westward almost to the Indiana state line, and
almost as far south as Lima, Ohio. The 101.5 frequency has featured some form of soft music format for decades, evolving from easy listening into mainstream AC.
</item 31>

<item 32>
Pennsylvania
Pennsylvania is the 33rd - largest state by area, and the 6th-most populous state according to the last official US census count in 2010. It is the 9th-most
densely populated of the 50 states. Pennsylvania's two most populous cities are Philadelphia (1,567,872), and Pittsburgh (303,625). The state capital and its
10th largest city is Harrisburg. Pennsylvania has 140 miles (225 km) of waterfront along Lake Erie and the Delaware Estuary.
</item 32>

<item 33>
Indianford, Wisconsin
Indianford (also Fosters Ferry, Fulton Center, Indian Ford, Morses Landing) is an unincorporated community located in the town of Fulton in Rock County,
Wisconsin, United States, on the Rock River. The Rock River is dammed at Indianford; this creates Lake Koshkonong upstream from the dam.
</item 33>

<item 34>
Esperance, Washington
Esperance is a census-designated place (CDP) in Snohomish County, Washington, United States. Esperance is an enclave of the city of Edmonds, WA. The population
was 3,601 at the 2010 census.
</item 34>

<item 35>
Weldon, California
Weldon is a census-designated place (CDP) in Kern County, California, United States. It sits at the southeast tip of Lake Isabella. Weldon is located
east-southeast of Wofford Heights, at an elevation of . The population was 2,642 at the 2010 census, up from 2,387 at the 2000 census.
</item 35>

<item 36>
Wysox Creek
Wysox Creek is a tributary of the Susquehanna River in Bradford County, Pennsylvania, in the United States. It is approximately long and flows through Windham
Township, Orwell Township, Rome Township, and Wysox Township. It is possible to canoe on part of the creek's length.
</item 36>

<item 37>
WUSH
WUSH is a country music formatted broadcast radio station licensed to Poquoson, Virginia, serving Hampton Roads. WUSH is owned and operated by Sinclair
Telecable, Inc.
</item 37>

<item 38>
WYFG
WYFG is a radio station simulcasting the Bible Broadcasting Network for the Gaffney, Spartanburg, and Greenville areas of South Carolina as well as some of the
western suburbs of the Charlotte area.
</item 38>

<item 39>
WZRO-LP
WZRO-LP (93.1 FM) was a radio station formerly licensed to Suwannee, Florida, United States. The station was owned by Suwannee River Fishing Association.
</item 39>

<item 40>
WFMK
WFMK (99.1 FM) is an adult contemporary radio station licensed to East Lansing, Michigan and serving the Lansing radio market. The station is owned by
Townsquare Media and broadcasts in HD radio.
</item 40>

<item 41>
WXKC
WXKC (99.9 FM, "Classy 100") is a radio station in Erie, Pennsylvania. It plays adult contemporary music and is owned by Cumulus Media.
</item 41>

<item 42>
WWBN
WWBN (101.5 FM, "Banana 101.5"), is a radio station broadcasting rock music to Flint and The Thumb areas of Michigan. Syndicated shows on Banana include the
morning comedy program "The Free Beer and Hot Wings Show", and music programs "Loudwire Nights with Toni Gonzalez " and "Hard Drive with Lou Brutus". It is also
the home of the weekly coach's show of the Ontario Hockey League's Flint Firebirds. It is owned by Townsquare Media and is a member of the Michigan Association
of Broadcasters.
</item 42>

<item 43>
WOLR
WOLR (91.3 FM) is a Christian contemporary music formatted radio station licensed to serve the community of Lake City, Florida, United States. The station's
broadcast license is held by Faith Radio Network, Inc.
</item 43>

<item 44>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 44>

<item 45>
Colorado Springs, Colorado
Colorado Springs is a home rule municipality that is the largest city by area in Colorado as well as the county seat and the most populous municipality of El
Paso County, Colorado, United States. Colorado Springs is located in the east central portion of the state. It is situated on Fountain Creek and is located 60
miles (97 km) south of the Colorado State Capitol in Denver.
</item 45>

<item 46>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 46>

<item 47>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 47>

<item 48>
Nemadji State Forest
The Nemadji State Forest is a state forest located primarily in Pine County, Minnesota. A small portion of the forest extends into neighboring Carlton County.
The eastern perimeter of the forest borders the state of Wisconsin. It is managed by the Minnesota Department of Natural Resources. Gray wolves, white-tailed
deer, and eagles are present in the forest.
</item 48>

<item 49>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 49>

<item 50>
WGFX
WGFX is a radio station broadcasting on the FM band at 104.5 MHz licensed to the city of Gallatin, Tennessee, but serving the Nashville market as a whole. It is
currently branded as 104.5 The Zone, broadcasting a sports talk format. It is owned by Cumulus Media and operates out of studios in Nashville's Music Row
district. Its transmitter is located just north of downtown Nashville.
</item 50>

<item 51>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 51>

<item 52>
WRLS-FM
WRLS-FM (92.3 FM) is a radio station licensed to serve the community of Hayward, Wisconsin, United States. The station's broadcast license is held by
Vacationland Broadcasting, Inc.
</item 52>

<item 53>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 53>

<item 54>
Fremont Correctional Facility
Fremont Correctional Facility (FCF) is a state prison located in the East Canon prison complex in Fremont County, just east of Canon City, Colorado.
</item 54>

<item 55>
WIKK
WIKK (103.5 FM, "The Eagle") is a radio station broadcasting a classic rock format and licensed to serve the community of Newton, Illinois, United States. The
station is currently owned by Forcht Broadcasting and features programming from Westwood One.
</item 55>

<item 56>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 56>

<item 57>
Charleston, South Carolina
Charleston is the oldest and largest city in the U.S. state of South Carolina, the county seat of Charleston County, and the principal city in the Charleston --
North Charleston -- Summerville Metropolitan Statistical Area. The city lies just south of the geographical midpoint of South Carolina's coastline and is
located on Charleston Harbor, an inlet of the Atlantic Ocean formed by the confluence of the Ashley and Cooper rivers. Charleston had an estimated population of
134,385 in 2016. The estimated population of the Charleston metropolitan area, comprising Berkeley, Charleston, and Dorchester counties, was 761,155 residents
in 2016, the third - largest in the state and the 78th - largest metropolitan statistical area in the United States.
</item 57>

<item 58>
WKTK
WKTK is a commercial radio station licensed in Crystal River, Florida, broadcasting to the Gainesville–Ocala, Florida area on 98.5 FM.
</item 58>

<item 59>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 59>

<item 60>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 60>

<item 61>
Hann Land District
Hann Land District is a land district (cadastral division) of Western Australia, located within the Eastern Land Division of the state. It spans roughly 24°00'S
- 25°40'S in latitude and 120°00'E - 121°40'E in longitude, east of the rabbit-proof fence. Part of the Canning Stock Route passes through the south-east of the
district. It is named in honour of explorer Frank Hann.
</item 61>

<item 62>
Washington (state)
Washington (/ ˈwɒʃɪŋtən / (listen)) is a state in the Pacific Northwest region of the United States. Named after George Washington, the first President of the
United States, the state was made out of the western part of the Washington Territory, which had been ceded by Britain in 1846 in accordance with the Oregon
Treaty in the settlement of the Oregon boundary dispute. It was admitted to the Union as the 42nd state in 1889. Olympia is the state capital. Washington is
sometimes referred to as Washington State or the State of Washington to distinguish it from Washington, D.C., the capital of the U.S., which is often shortened
to Washington.
</item 62>

<item 63>
Świecie County
Świecie County () is a unit of territorial administration and local government (powiat) in Kuyavian-Pomeranian Voivodeship, north-central Poland. It came into
being on January 1, 1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Świecie, which lies
north of Toruń and north-east of Bydgoszcz. The only other town in the county is Nowe, lying north-east of Świecie.
</item 63>

<item 64>
Wedington Woods, Arkansas
Wedington Woods is an unincorporated community in Litteral Township, Washington County, Arkansas, United States. It is located west of Fayetteville, north of
Wedington Drive. A small grass airport exists named Wedington Woods Airport.
</item 64>

<item 65>
Susie, Washington
Susie is an unincorporated community in Benton County, Washington, United States, located approximately 25 miles southwest of Othello on the Hanford Nuclear
Reservation.
</item 65>

<item 66>
WFBG
WFBG (1290 AM) is a news/talk radio station broadcasting in Altoona, Pennsylvania. WFBG originally broadcast on the frequency of 1310 kilohertz and was known as
"The Voice of the Alleghenies".
</item 66>

<item 67>
WOCA
WOCA is a commercial radio station in Ocala, Florida, broadcasting to the Ocala area on 1370 AM. WOCA broadcasts a variety of syndicated and
conservative-leaning programs, including "The Glenn Beck Program" and "The Clark Howard Show" each weekday, and Fox Sports Radio on weekends. The station also
produces shows for a number of local commentators. WOCA signed on on November 19, 1957 as WHYS. In 1959, the call letters were changed to WKOS. In 1965, the
station adopted a Top 40 format as WWKE. The station then switched to the current calls, WOCA in 1983.
</item 67>

<item 68>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 68>

<item 69>
WAJI
WAJI (95.1 FM) is a radio station broadcasting an adult contemporary format. Licensed to Fort Wayne, Indiana, United States, the station is currently owned by
Sarkes Tarzian, Inc.
</item 69>

<item 70>
Tallahassee, Florida
Tallahassee / ˌtæləˈhæsi / is the capital of the U.S. state of Florida. It is the county seat and only incorporated municipality in Leon County. Tallahassee
became the capital of Florida, then the Florida Territory, in 1824. In 2016, the population was 190,894, making it the 7th - largest city in the U.S state of
Florida, and the 126th - largest city in the United States. The population of the Tallahassee metropolitan area was 379,627 as of 2016. Tallahassee is the
largest city in the Florida Panhandle region, and the main center for trade and agriculture in the Florida Big Bend and Southwest Georgia regions.
</item 70>

<item 71>
Falling Waters, West Virginia
Falling Waters is a census-designated place (CDP) on the Potomac River in Berkeley County, West Virginia. It is located along Williamsport Pike (US 11) north of
Martinsburg. According to the 2010 census, Falling Waters has a population of 876. An 1887 "Scientific American" article claimed that the first U.S. railroad
was built in Falling Waters in 1814.
</item 71>

<item 72>
Wright, Florida
Wright is a census-designated place (CDP) in Okaloosa County, Florida, United States. The population was 23,127 at the 2010 United States Census. It is part of
the Fort Walton Beach–Crestview–Destin Metropolitan Statistical Area.
</item 72>

<item 73>
WFGS
WFGS-FM (103.7 FM, "Froggy 103.7") is a radio station located in Murray, Kentucky licensed by the Federal Communications Commission (FCC) and owned by Forever
Communications. The station airs a country music format. Froggy 103.7 is one of the most listened to radio stations in Western Kentucky and Northwest Tennessee
for country music.
</item 73>

<item 74>
WJLU
WJLU is a Christian radio station broadcasting on 89.7 FM, licensed to New Smyrna Beach, Florida, and serving Daytona Beach, Florida, New Smyrna Beach, Florida,
and Deltona, Florida. The station's format consists of Christian contemporary music and Christian talk and teaching. WJLU's programming is also heard on sister
station WJLH 90.3 in Flagler Beach, Florida, and is heard locally on translators in Daytona Beach, Florida, DeLand, Florida, and Deltona, Florida. The station
began broadcasting on October 7, 1989, and had an ERP of 1,000 watts at 200 feet.
</item 74>

<item 75>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 75>

<item 76>
Mecklenburg County, North Carolina
Mecklenburg County is a county located on the border in the southwestern part of the state of North Carolina, in the United States. As of the 2010 census, the
population was 919,628. It increased to 1,034,070 as of the 2015 estimate, making it the most populous county in North Carolina and the first county in the
Carolinas to surpass 1 million in population. Its county seat and largest city is Charlotte.
</item 76>

<item 77>
WFFG-FM
WFFG-FM (100.3 FM), known as "Froggy 100.3", is a country music radio station in the United States, licensed to Warrensburg, New York, and owned by Pamal
Broadcasting. The station broadcasts 24 hours a day on 100.3 MHz with 1,450 watts effective radiated power from a transmitter located near Black Spruce mountain
in the town of Warrensburg, Warren County, New York. (shared with WCKM-FM, WCQL and the former location of WNYQ, now WQSH in the Albany market), and serves the
Adirondack Region and the Capital District of New York.
</item 77>

<item 78>
Jacksonville, Florida
Jacksonville is the largest city by population in the U.S. state of Florida, and the largest city by area in the contiguous United States. It is the county seat
of Duval County, with which the city government consolidated in 1968. Consolidation gave Jacksonville its great size and placed most of its metropolitan
population within the city limits; with an estimated population of 853,382 in 2014, it is the most populous city proper in Florida and the Southeast, and the
12th most populous in the United States. Jacksonville is the principal city in the Jacksonville metropolitan area, with a population of 1,345,596 in 2010.
</item 78>

<item 79>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 79>

<item 80>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 80>

<item 81>
Greenville County, South Carolina
Greenville County is a county located in the state of South Carolina, in the United States. As of the 2010 census, the population was 451,225, making it the
most populous county in the state. In 2017, the estimated population of the county was 506,837. Its county seat is Greenville. The county is also home to the
Greenville County School District, the largest school system in South Carolina. County government is headquartered at Greenville County Square.
</item 81>

<item 82>
WRNX
WRNX (100.9 FM) is an American radio station licensed to serve the community of Amherst, Massachusetts. The station is owned by iHeartMedia and the broadcast
license is held by CC Licenses, LLC.
</item 82>

<item 83>
WMMW
WMMW (1470 AM) is a radio station licensed to Meriden, Connecticut. broadcasting a talk radio format. WMMW is part of a three station simulcast, along with 610
WSNG, Torrington and the home base, 1360 WDRC (AM), Hartford. The three stations use the slogan "The Talk of Connecticut" featuring a local morning show and
syndicated programs the rest of the day, including Michael Savage. The station is owned by Red Wolf Broadcasting and features programming from Fox News Radio,
Talk Radio Network and Westwood One. The station provides a blend of issue-oriented talk, news and information.
</item 83>

<item 84>
Wassaw Sound
Wassaw Sound is a bay of the Atlantic Ocean on the coast of Georgia, United States near Savannah at the mouth of the Wilmington River.
</item 84>

<item 85>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 85>

<item 86>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 86>

<item 87>
WGCK-FM
WGCK-FM is a Contemporary Christian-formatted broadcast radio station licensed to Coeburn, Virginia, serving Dickenson and Wise counties in Virginia and Letcher
County in Kentucky. WGCK-FM is owned and operated by Letcher County Broadcasting, Inc.
</item 87>

<item 88>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 88>

<item 89>
New York City
In 2014, the city had an estimated population density of 27,858 people per square mile (10,756/km²), rendering it the most densely populated of all
municipalities housing over 100,000 residents in the United States; however, several small cities (of fewer than 100,000) in adjacent Hudson County, New Jersey
are more dense overall, as per the 2000 Census. Geographically co-extensive with New York County, the borough of Manhattan's population density of 71,672 people
per square mile (27,673/km²) makes it the highest of any county in the United States and higher than the density of any individual American city.
</item 89>

<item 90>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 90>

<item 91>
List of counties in Maine
This is a list of the sixteen counties in the U.S. state of Maine. Before statehood, Maine was officially part of the state of Massachusetts and was called the
District of Maine. Maine was granted statehood on March 15, 1820 as part of the Missouri Compromise. Nine of the sixteen counties had their borders defined
while Maine was still part of Massachusetts, and hence are older than the state itself. Even after 1820, the exact location of the northern border of Maine was
disputed with Britain, until the question was settled and the northern counties signed their final official form, the Webster - Ashburton Treaty, signed in
1842. Almost all of Aroostook County was disputed land until the treaty was signed.
</item 91>

<item 92>
WKDM
WKDM 1380 is a United States ethnic brokered radio station licensed to New York City. The station is owned by Multicultural Broadcasting and airs programming in
Mandarin Chinese, 24 hours a day from Monday to Friday. On the weekends, it broadcasts in Mexican Spanish for a Mexican audience. Its transmitting facility is
located in Carlstadt, New Jersey.
</item 92>

<item 93>
WGSX
WGSX (104.3 FM) is a radio station licensed to Lynn Haven, Florida, United States. The station serves the Panama City area. The station is owned by Horizon
Broadcasting Company, Inc.
</item 93>

<item 94>
Wil
Wil is the third largest city in the Canton of St. Gallen, after the city of St. Gallen and Rapperswil-Jona, a twin city that merged in 2006. The municipality
of Bronschhofen merged into Wil on 1 January 2013. After the merger the Community Identification Number changed from 3425 to 3427.
</item 94>

<item 95>
WNAM
WNAM (1280 AM) is an adult standards formatted radio station licensed to Neenah-Menasha, Wisconsin, that serves the Appleton-Oshkosh area. The station is owned
by Cumulus Media. It uses the "America's Best Music" format supplied by co-owned Westwood One, that combines soft oldies and soft adult contemporary music with
a few standards songs each hour.
</item 95>

<item 96>
Naselle, Washington
Naselle is a census-designated place (CDP) in Pacific County, Washington, United States. The population was 419 at the 2010 census. Though very near Columbia
River's estuary, the valley's Naselle River flows west into nearby Willapa Bay and then into the Pacific Ocean. Close about the town lie the evergreen-covered
Willapa Hills. The river's name has been spelled Nasel and Nasal. An early settler along the river called it the Kenebec. The name comes from the Nisal Indians,
a Chinookan tribe formerly residing on the river.
</item 96>

<item 97>
List of counties in Florida
There are 67 counties in the state of Florida. It became a territory of the U.S. in 1821 with two counties complementing the provincial divisions retained as a
Spanish territory: Escambia to the west and St. Johns to the east, divided by the Suwannee River. All of the other counties were apportioned from these two
original counties. Florida became the 27th U.S. state in 1845, and its last county was created in 1925 with the formation of Gilchrist County from a segment of
Alachua County. Florida's counties are subdivisions of the state government. In 1968, counties gained the power to develop their own charters. All but two of
Florida's county seats are incorporated municipalities. The exceptions are Crawfordville, county seat of rural Wakulla County, and East Naples, located outside
Naples city limits in Collier County.
</item 97>

<item 98>
Washington State Prison
Washington State Prison is located in Davisboro in Washington County, Georgia. It is a facility for a maximum of 1548 adult male inmates at minimum and medium
security. It is a part of the Georgia Department of Corrections.
</item 98>

<item 99>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 99>

<item 100>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 100>
=== END ITEM id=d6d59cdaea33b67c ===

=== ITEM id=8612da220c0d2943 ===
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
Menomonie (town), Wisconsin
Menomonie is a town in Dunn County, Wisconsin, United States. The population was 3,174 at the 2000 census. The unincorporated communities of Cedar Falls and
Irvington lie within the town, as does most of the City of Menomonie.
</item 1>

<item 2>
Nepeuskun, Wisconsin
Nepeuskun, sometimes called Nepeuskin is a town in Winnebago County, Wisconsin, United States. The population was 710 at the 2010 census. The unincorporated
communities of Koro and Rush Lake are located in the town.
</item 2>

<item 3>
Calamus, Wisconsin
Calamus is a town in Dodge County, Wisconsin, United States. The population was 1,005 at the 2000 census. The unincorporated community of South Beaver Dam is
located in the town. The unincorporated community of Lost Lake is also located partially in the town.
</item 3>

<item 4>
Area codes 715 and 534
North American telephone area codes 715 and 534 are state of Wisconsin area codes covering most of the northern part of the state.
</item 4>

<item 5>
Wausaukee (town), Wisconsin
Wausaukee is a town in Marinette County, Wisconsin, United States. The estimated population was 573 in 2011. The Village of Wausaukee is located within the
town. The unincorporated community of Cedarville is located partially in the town.
</item 5>

<item 6>
Pierce Manufacturing
Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus and a wholly owned subsidiary of Oshkosh
Corporation. Pierce was acquired by Oshkosh in 1996 and is currently the largest fire apparatus company in the world. The company was founded in 1913 by
Humphrey Pierce and his son Dudley as the Pierce Auto Body Works Inc., and concentrated on building custom truck bodies for the Ford Model T. The first
production facility was designed in 1917 and enlarged in 1918 by architect Wallace W. DeLong. From the 1960s to the early 1980s, Pierce was primarily known for
building custom bodies on commercial and other manufacturer's custom chassis, and was considered an original equipment manufacturer (OEM).
</item 6>

<item 7>
Hill, Wisconsin
Hill is a town in Price County, Wisconsin, United States. The population was 364 at the 2000 census. Timms Hill, the highest point in Wisconsin, is located in
the town of Hill.
</item 7>

<item 8>
Central Wisconsin Airport
Central Wisconsin Airport , referred to as "C-Way", is a public airport located southeast of the central business district of Mosinee, in Marathon County,
Wisconsin, United States. It is owned by Marathon County and Portage County. It is included in the Federal Aviation Administration (FAA) National Plan of
Integrated Airport Systems for 2019–2023, in which it is categorized as a non-hub primary commercial service facility. It is the fifth busiest of eight
commercial airports in Wisconsin in terms of passengers served.
</item 8>

<item 9>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 9>

<item 10>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 10>
=== END ITEM id=8612da220c0d2943 ===

=== ITEM id=57992f017f479b1e ===
Gold sentences and facts:
Sentence 0: The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch Library in downtown Yuma.
  Fact 0.0: The Yuma County Library District serves the population of Yuma County, Arizona.
  Fact 0.1: Today the library district consists of the nearly 80,000 square foot Main Library located in Yuma.
  Fact 0.2: The library district has branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll.
  Fact 0.3: The first Yuma Library was a Carnegie library.
  Fact 0.4: The first Yuma Library opened February 24, 1921, with 1,053 volumes and seating for 20 persons.
  Fact 0.5: The Yuma Carnegie Library is located in Sunset Park.
  Fact 0.6: The Yuma Carnegie Library underwent several expansions and renovations over the years.
  Fact 0.7: The Yuma Carnegie Library underwent a $4.2 million renovation completed in 2009.
  Fact 0.8: The Yuma Carnegie Library still operates today as the Heritage Branch Library in downtown Yuma.
Sentence 1: Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
  Fact 1.0: Both the council members and the mayor serve four-year terms.
  Fact 1.1: Neither council members nor the mayor face term limits.
  Fact 1.2: Council members are nominated by their wards via a ward-level primary held in September.
  Fact 1.3: The top vote-earners from each party then compete at-large for their ward's seat on the November ballot.
  Fact 1.4: On election day the whole city votes on all the council races up for that year.
  Fact 1.5: Council elections are staggered: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same year.
  Fact 1.6: Wards 1, 2, and 4 were most recently up for election in 2011.
  Fact 1.7: Wards 3, 5, and 6 share another election year.
  Fact 1.8: Wards 3, 5, and 6 were most recently up for election in 2013.
Sentence 2: Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix. It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
  Fact 2.0: Tucson is located 118 mi (190 km) southeast of Phoenix.
  Fact 2.1: Tucson is located 60 mi (97 km) north of the United States-Mexico border.
  Fact 2.2: The 2010 United States Census puts the city of Tucson's population at 520,116.
  Fact 2.3: The 2010 United States Census puts the Tucson metropolitan area population at 980,263.
  Fact 2.4: In 2009, Tucson ranked as the 32nd largest city in the United States.
  Fact 2.5: In 2009, Tucson ranked as the 52nd largest metropolitan area in the United States.
  Fact 2.6: Tucson is a major city in the Arizona Sun Corridor.
  Fact 2.7: Tucson is the largest city in southern Arizona.
  Fact 2.8: Tucson is the second largest city in Arizona, after Phoenix.
  Fact 2.9: Tucson is the largest city in the area of the Gadsden Purchase.
  Fact 2.10: As of 2015, the Greater Tucson Metro area has exceeded a population of 1 million.
Sentence 3: The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010 census.
  Fact 3.0: The City of Yuma is a Home Rule Municipality.
  Fact 3.1: The City of Yuma is the most populous city in Yuma County, Colorado, United States.
  Fact 3.2: The population of the City of Yuma was 3,524 at the 2010 census.

Retrieved items:
<item 1>
Term limits in the United States
Office Term limits President Limited to being elected to a total of 2 four - year terms. A President by succession who completes more than two years of a former
President's unfinished term may be elected in his or her own right only once, and 2 more four - year terms are permitted if they complete two years or less.
Becoming a President by succession may happen to someone an unlimited number of times, for example, if he or she is Vice President and the President dies,
resigns or is removed from office via impeachment conviction. Vice President Unlimited four - year terms House of Representatives Unlimited two - year terms
Senate Unlimited six - year terms Supreme Court No term limits, appointed to serve ``during good behavior ''(but can be impeached and removed from office for``
high Crimes and Misdemeanors''); in practice a Justice serves until death or stepping down (by retirement or resignation)
</item 1>

<item 2>
Yuma County Library District
The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main
Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie
library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions
and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch
Library in downtown Yuma.
</item 2>

<item 3>
Yuma, Colorado
The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010
census.
</item 3>

<item 4>
Mayor of Jersey City, New Jersey
The Mayor of the City of Jersey City is the head of the executive branch of government of Jersey City, New Jersey, United States. The mayor has the duty to
enforce the municipal charter and ordinances; prepare the annual budget; appoint deputy mayors, department heads, and aides; and approve or veto ordinances
passed by the City Council. The mayor is popularly elected in a nonpartisan general election. The office is held for a four - year term without term limits,
although the current term is a four - and - a-half - year term, due to a change in election dates.
</item 4>

<item 5>
Term of office
In the United States, the president of the United States is elected indirectly through the United States Electoral College to a four - year term, with a term
limit of two terms (totaling eight years) or a maximum of ten years if the president acted as president for two years or less in a term where another was
elected as president, imposed by the Twenty - second Amendment to the United States Constitution, ratified in 1951.
</item 5>

<item 6>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 6>

<item 7>
Białystok
Białystok, like other major cities in Poland, is a city county (). The Legislative power in the city is vested in the unicameral Białystok City Council (),
which has 28 members. Council members are elected directly every four years, one of whom is the mayor, or President of Białystok (). Like most legislative
bodies, the City Council divides itself into committees which have the oversight of various functions of the city government. Bills passed by a simple majority
are sent to the mayor, who may sign them into law. If the mayor vetoes a bill, the Council has 30 days to override the veto by a two-thirds majority vote. The
current President of Białystok, elected for his first term in 2006, is Tadeusz Truskolaski won the elections as the Civic Platform's candidate, however, he has
no official connection with the party. In the first round of the elections he received 49% of the votes (42,889 votes altogether). In the later runoff he
defeated his rival candidate Marek Kozlowski from Law and Justice (), receiving 67% of the votes cast (53,018 votes).
</item 7>

<item 8>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 8>

<item 9>
Tucson, Arizona
Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held
in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole
city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same
year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
</item 9>

<item 10>
Gadsden, Arizona
Gadsden is a census-designated place (CDP) in Yuma County, Arizona, United States. The population was 953 at the 2000 census. It is part of the Yuma
Metropolitan Statistical Area.
</item 10>
=== END ITEM id=57992f017f479b1e ===

=== ITEM id=80619247bffe365d ===
Gold sentences and facts:
Sentence 0: Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last Knight.
  Fact 0.0: Liam Thomas Garrigan was born on 17 October 1981.
  Fact 0.1: Liam Thomas Garrigan is an English theatre actor.
  Fact 0.2: Liam Thomas Garrigan is an English television actor.
  Fact 0.3: As a youth, Liam Thomas Garrigan attended classes at Kingston upon Hull's Northern Stage Company.
  Fact 0.4: As a youth, Liam Thomas Garrigan was a student at Wyke College, Kingston upon Hull.
  Fact 0.5: Liam Thomas Garrigan's first television role was as Nic Yorke in the BBC continuing drama series Holby City.
  Fact 0.6: Liam Thomas Garrigan is best known for his role as Ian Al-Harazi on the Fox series 24: Live Another Day.
  Fact 0.7: Liam Thomas Garrigan is best known for his role as King Arthur in the ABC series Once Upon a Time.
  Fact 0.8: Liam Thomas Garrigan is best known for his role in Transformers: The Last Knight.
Sentence 1: In Arthurian romance, a number of explanations are given for Arthur's possession of Excalibur. In Robert de Boron's Merlin, the first tale to mention the ``sword in the stone ''motif, Arthur obtained the British throne by pulling a sword from an anvil sitting atop a stone that appeared in a churchyard on Christmas Eve. In this account, the act could not be performed except by`` the true king,'' meaning the divinely appointed king or true heir of Uther Pendragon. This sword is thought by many to be the famous Excalibur, and its identity is made explicit in the later Prose Merlin, part of the Lancelot - Grail cycle. This version also appears in the 1938 Arthurian novel The Sword in the Stone by British author T.H. White, and the Disney adaptation. They both quote the line from Thomas Malory in the 15th century; ``Whoso Pulleth Out This Sword of this Stone and Anvil, is Rightwise King Born of all England ''. The challenge of drawing a sword from a stone also appears in the Arthurian legends of Galahad, whose achievement of the task indicates that he is destined to find the Holy Grail,
  Fact 1.0: In Arthurian romance, a number of explanations are given for Arthur's possession of Excalibur.
  Fact 1.1: In Robert de Boron's Merlin, the first tale to mention the 'sword in the stone' motif, Arthur obtained the British throne by pulling a sword from an anvil.
  Fact 1.2: In Robert de Boron's Merlin, the anvil sat atop a stone that appeared in a churchyard on Christmas Eve.
  Fact 1.3: In Robert de Boron's Merlin, the sword-pulling act could not be performed except by 'the true king'.
  Fact 1.4: In that account, 'the true king' meant the divinely appointed king or true heir of Uther Pendragon.
  Fact 1.5: The sword is thought by many to be the famous Excalibur.
  Fact 1.6: The identity of the sword as Excalibur is made explicit in the later Prose Merlin, part of the Lancelot-Grail cycle.
  Fact 1.7: The Prose Merlin version also appears in the 1938 Arthurian novel The Sword in the Stone by British author T.H. White.
  Fact 1.8: The Prose Merlin version also appears in the Disney adaptation.
  Fact 1.9: T.H. White and the Disney adaptation both quote the line from Thomas Malory in the 15th century: 'Whoso Pulleth Out This Sword of this Stone and Anvil, is Rightwise King Born of all England'.
  Fact 1.10: The challenge of drawing a sword from a stone also appears in the Arthurian legends of Galahad.
  Fact 1.11: Galahad's achievement of the task indicates that he is destined to find the Holy Grail.

Retrieved items:
<item 1>
Lily (Once Upon a Time)
When Emma Swan discovers that a former friend from her past, Lily, is Maleficent's long lost daughter, she embarks on a quest to find her and bring her back to
Storybrooke in order to reunite her with Maleficent, and Regina teams up with her in an effort to warn Robin Hood about Zelena, but the two are about to face
what awaits them outside Storybrooke. Inside Storybrooke, Gold finds himself dealing with Belle, and back in Emma's past, her friendship with Lily after she is
placed in a foster home could threaten their future.
</item 1>

<item 2>
Snow White and the Huntsman
Kristen Stewart as Snow White Raffey Cassidy as young Snow White Chris Hemsworth as Eric the Huntsman Charlize Theron as Queen Ravenna, Snow White's evil
stepmother Izzy Meikle - Small as young Ravenna Sam Claflin as William, son of Duke Hammond Xavier Atkins as young William Sam Spruell as Finn, Ravenna's
brother and enforcer Elliot Reeve as young Finn Vincent Regan as Duke Hammond, William's father Lily Cole as Greta, a young girl who befriends Snow White Noah
Huntley as King Magnus, Snow White's father Liberty Ross as Queen Eleanor, Snow White's mother Chris Obi as the voice of Mirror Man, the physical form of the
Magic Mirror Rachael Stirling as Anna Hattie Gotobed as Lily Greg Hicks as Black Knight General Peter Ferdinando as Black Knight Anastasia Hille as Ravenna's
Mother
</item 2>

<item 3>
Adewale Akinnuoye-Agbaje
Adewale Akinnuoye - Agbaje (/ ˌædeɪˈwɑːleɪ ˌækɪˈnuː. eɪ ɑː ɡˈbɑːdʒeɪ /; born 22 August 1967) is an English actor and former fashion model. He is best known for
his roles as Lock - Nah in The Mummy Returns, Nykwana Wombosi in The Bourne Identity, Mr. Eko on Lost, and Simon Adebisi on Oz. His more recent roles include
Malko in the fifth season of the HBO series Game of Thrones, providing the voice to the title character on the animated series Major Lazer, Dave Duerson in the
NFL biopic drama Concussion, and Killer Croc in Suicide Squad.
</item 3>

<item 4>
Emilie de Ravin
Emilie de Ravin (/ ˈɛməli də ˈrævɪn /; born 27 December 1981) is an Australian actress. She starred as Tess Harding on Roswell (2000 -- 2002), Claire Littleton
on the ABC drama Lost (2004 -- 2010), and as Belle on the ABC drama Once Upon a Time (2012 -- 2017, 2018).
</item 4>

<item 5>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle and Lila West in the Showtime series Dexter.
She is also known for her recurring roles as Gaia in the Starz miniseries Spartacus: Gods of the Arena, as Olivia Charles in The CW series Ringer, as Helena G.
Wells in the Syfy series Warehouse 13, as Stahma Tarr in the Syfy series Defiance, and as the Black Fairy in Once Upon a Time.
</item 5>

<item 6>
Liam Garrigan
Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage
Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is
best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last
Knight.
</item 6>

<item 7>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 7>

<item 8>
Emilie de Ravin
Emilie de Ravin (/ ˈɛməli də ˈrævɪn /; born 27 December 1981) is an Australian actress. She starred as Tess Harding on Roswell, Claire Littleton on the ABC
drama Lost, and as Belle on the ABC drama Once Upon a Time.
</item 8>

<item 9>
Excalibur
In Arthurian romance, a number of explanations are given for Arthur's possession of Excalibur. In Robert de Boron's Merlin, the first tale to mention the
``sword in the stone ''motif, Arthur obtained the British throne by pulling a sword from an anvil sitting atop a stone that appeared in a churchyard on
Christmas Eve. In this account, the act could not be performed except by`` the true king,'' meaning the divinely appointed king or true heir of Uther Pendragon.
This sword is thought by many to be the famous Excalibur, and its identity is made explicit in the later Prose Merlin, part of the Lancelot - Grail cycle. This
version also appears in the 1938 Arthurian novel The Sword in the Stone by British author T.H. White, and the Disney adaptation. They both quote the line from
Thomas Malory in the 15th century; ``Whoso Pulleth Out This Sword of this Stone and Anvil, is Rightwise King Born of all England ''. The challenge of drawing a
sword from a stone also appears in the Arthurian legends of Galahad, whose achievement of the task indicates that he is destined to find the Holy Grail,
</item 9>

<item 10>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle (2004 -- 2012), Lila West in the Showtime
series Dexter (2007), Gaia in the Starz miniseries Spartacus: Gods of the Arena (2011), Olivia Charles in The CW series Ringer (2011 -- 2012), Helena G. Wells
in the Syfy series Warehouse 13 (2010 -- 2014), Stahma Tarr in the Syfy series Defiance (2013 -- 2015), Fiona / the Black Fairy in the ABC series Once Upon a
Time (2016 -- 2017) and Antoinette in the CW series The Originals (2018).
</item 10>

<item 11>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 11>

<item 12>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 12>

<item 13>
The White Princess (miniseries)
Goodall is the only actor appearing in both The White Queen and The White Princess. Amy Manson as Catherine ``Cathy ''Gordon, wife of Perkin Warbeck Adrian
Rawlins as John de la Pole, Duke of Suffolk, husband of Eliza de la Pole Vincent Regan as Jasper Tudor, the King's uncle Suki Waterhouse as Cecily of York, the
Queen's sister Joanne Whalley as Margaret, Duchess of Burgundy, the Queen's paternal aunt Andrew Whipp as Sir Richard Pole, husband of Maggie Plantagenet
Michelle Fairley as Margaret Beaufort, the King's mother
</item 13>

<item 14>
Once Upon a Time in Wonderland
Once Upon a Time in Wonderland is an American fantasy - drama series that aired on ABC from October 10, 2013 to April 3, 2014. It was created by Edward Kitsis,
Adam Horowitz, Zack Estrin, and Jane Espenson for ABC Studios. The program is a spin - off of the prior ABC series Once Upon a Time and aired on ABC at 8: 00 pm
Eastern / 7: 00 pm Central on Thursday nights in the 2013 -- 14 television season beginning October 10, 2013.
</item 14>

<item 15>
Freddie Stroma
Frederic Wilhelm C.J. Sjöström (born 8 January 1987), known professionally as Freddie Stroma, is a British actor and model, best known for playing Cormac
McLaggen in the Harry Potter film series and Luke in the 2011 musical comedy film A Cinderella Story: Once Upon a Song. He starred as Adam Cromwell on the
dramedy series Unreal, which premiered on Lifetime in June 2015. He starred as Brit Vayner in the 2016 Michael Bay war film, 13 Hours: The Secret Soldiers of
Benghazi. In 2016, he played H.G. Wells in the ABC series, Time After Time.
</item 15>

<item 16>
Broken (Once Upon a Time)
``Broken ''was co-written by co-creators Edward Kitsis and Adam Horowitz, while being directed by V veteran Ralph Hemecker. With the curse broken in the first
season finale, the writers felt that they could now go farther with each of the characters. In an attempt to instill a`` whole different vibe'' into the series,
they envisioned a larger ambition than the previous season. Horowitz explained, ``We have been allowed to do more at the start of the (season). Without
addressing the budget, everybody at the studio is on board with this as a big - canvas show... A lot of it actually is the learning - curve aspect of season 1,
where we figured out what we can do and how to do it well. We learned how to maximize our bang for our buck. The biggest key is time. If we can figure out our
stories far enough in advance, the more time our effects team and department heads will have. ''
</item 16>

<item 17>
Aidan Turner
Aidan Turner (born 19 June 1983) is an Irish actor. He is best known for his roles as Kíli in the three - part fantasy film The Hobbit and Ross Poldark in the
2015 BBC adaptation of The Poldark Novels by Winston Graham. Notable television roles include those of Dante Gabriel Rossetti in Desperate Romantics, Ruairí
McGowan in The Clinic, and John Mitchell in the supernatural drama series Being Human.
</item 17>

<item 18>
List of Once Upon a Time characters
As the season progresses, Rumple's quest to reunite with her seems hopeless, until the series finale ``Leaving Storybrooke '', in which he sacrifices his heart
to save the Captain Hook from the Wish Realm. Upon his death, Belle appears to him on Mount Olympus in her signature golden dress. The two embrace and dance
together.
</item 18>

<item 19>
Manu Bennett
Jonathan Manu Bennett (born 10 October 1969) is a New Zealand - Australian actor. He is primarily known for portraying characters in epic fantasy works, such as
Crixus in the TV series Spartacus, Allanon in The Shannara Chronicles, Slade Wilson / Deathstroke in Arrow, and Azog the Defiler in the Hobbit film trilogy.
</item 19>

<item 20>
The White Princess (miniseries)
Jodie Comer as Elizabeth ``Lizzie ''of York, the Queen of England Rebecca Benson as Margaret`` Maggie'' Plantagenet, the Queen's paternal cousin, sister of
Teddy Jacob Collins - Levy as Henry VII, the King of England, Elizabeth's husband Kenneth Cranham as Bishop (later Cardinal) John Morton, a confidant of the
King's mother Essie Davis as Dowager Queen Elizabeth Woodville, the Queen's mother Rossy de Palma as Isabella I of Castile, the Queen of Castile Richard Dillane
as Thomas Stanley, Margaret Beaufort's husband Anthony Flanagan as Francis Lovell, a Yorkist supporter Patrick Gibson as Perkin Warbeck, a pretender to the
English crown and husband of Cathy Gordon Caroline Goodall as Cecily Neville, Duchess of York, the Queen's paternal grandmother. Goodall is the only actor
appearing in both The White Queen and The White Princess.
</item 20>
=== END ITEM id=80619247bffe365d ===
