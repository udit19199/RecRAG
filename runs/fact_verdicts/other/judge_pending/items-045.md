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

=== ITEM id=048090df034c8f14 ===
Gold sentences and facts:
Sentence 0: The Homestead Acts were several United States federal laws that gave an applicant ownership of land , typically called a `` homestead , '' at no cost . In all , more than 270 million acres of public land , or nearly 10 % of the total area of the U.S. , was given away free to 1.6 million homesteaders ; most of the homesteads were west of the Mississippi River .
  Fact 0.0: The Homestead Acts were several United States federal laws.
  Fact 0.1: The Homestead Acts gave an applicant ownership of land.
  Fact 0.2: The land given under the Homestead Acts is typically called a homestead.
  Fact 0.3: The land was given at no cost.
  Fact 0.4: More than 270 million acres of public land were given away free under the Homestead Acts.
  Fact 0.5: The 270 million acres of public land were nearly 10% of the total area of the U.S.
  Fact 0.6: The public land was given away free to 1.6 million homesteaders.
  Fact 0.7: Most of the homesteads were west of the Mississippi River.
Sentence 1: An extension of the Homestead Principle in law , the Homestead Acts were an expression of the `` Free Soil '' policy of Northerners who wanted individual farmers to own and operate their own farms , as opposed to Southern slave - owners who wanted to buy up large tracts of land and use slave labor , thereby shutting out free white men .
  Fact 1.0: The Homestead Acts were an extension of the Homestead Principle in law.
  Fact 1.1: The Homestead Acts were an expression of the 'Free Soil' policy of Northerners.
  Fact 1.2: Northerners with the Free Soil policy wanted individual farmers to own and operate their own farms.
  Fact 1.3: Southern slave-owners, as opposed to Northerners, wanted to buy up large tracts of land.
  Fact 1.4: Southern slave-owners wanted to use slave labor on large tracts of land.
  Fact 1.5: Southern slave-owners' land purchases would shut out free white men.

Retrieved items:
<item 1>
Homestead Acts
They had to live there for five years , build a house and cultivate a third of the land , if already open , or a fifth if bush had to be cleared . The land was
forfeited if they did n't clear enough bush . This contributed to rapid deforestation . Elsewhere in the British Empire ( edit ) Similar in intent , the British
Crown Lands Acts were extended to several of the Empire 's territories , and many are still in effect , to some extent , today . For instance , the Australian
selection acts were passed in the various Australian colonies following the first , in 1861 , in New South Wales . In popular Culture ( edit ) Laura Ingalls
Wilder 's Little House on the Prairie series describes her father and family claiming a homestead in Kansas , and later Dakota Territory . Willa Cather 's
novels , O Pioneers ! and My Ántonia , feature families homesteading on the Great Plains . Oscar Micheaux 's novel , The Homesteader : a Novel ( 1917 ) , is a
semi-autobiographical story of an African American homesteader in South Dakota shortly after the turn of the 20th century .
</item 1>

<item 2>
Homestead Acts
The Homestead Act of 1860 did pass in Congress , but it was vetoed by President James Buchanan , a Democrat . After the Southern states seceded from the Union
in 1861 ( and their representatives had left Congress ) , the bill passed and was signed into law by President Abraham Lincoln ( May 20 , 1862 ) . Daniel
Freeman became the first person to file a claim under the new act . Between 1862 and 1934 , the federal government granted 1.6 million homesteads and
distributed 270,000,000 acres ( 420,000 sq mi ) of federal land for private ownership . This was a total of 10 % of all land in the United States . Homesteading
was discontinued in 1976 , except in Alaska , where it continued until 1986 . About 40 % of the applicants who started the process were able to complete it and
obtain title to their homesteaded land .
</item 2>

<item 3>
The Homestead Acts were U.S. federal laws granting public land—usually free—to applicants who settled and improved it. More than 1.6 million homesteaders
received over 270 million acres, nearly 10% of U.S. territory, mostly west of the Mississippi. The laws advanced the Northern “Free Soil” ideal of independent
farmers rather than large slave-worked estates. The 1862 act allowed adults who had not fought against the U.S. to apply. An earlier
</item 3>

<item 4>
Westward Expansion Trails
From their labors arose the State of Deseret , later to become the Utah Territory , and finally the State of Utah . The Mormon pioneers shared similar
experiences with others traveling west : the drudgery of walking hundreds of miles , suffocating dust , violent thunderstorms , mud , temperature extremes , bad
water , poor forage , sickness , and death . They recorded their experiences in journals , diaries , and letters . The Mormons , however , were a unique part of
this migration . Their move to the Valley of the Great Salt Lake was a response to their violent expulsion from Missouri and Illinois . As it was also motivated
by a desire to maintain a religious and cultural identity it was necessary to find an isolated area where they could permanently settle and practice their
religion in peace . Southern Emigrant Trail ( edit ) Main article : Southern Emigrant Trail The Southern Emigrant Trail was a major land route for immigration
into California from the eastern United States that followed the Santa Fe Trail to New Mexico during the California Gold Rush .
</item 4>

<item 5>
Westward Expansion Trails
It was the only practical way for settlers in wagons without tools , livestock , or supplies to cross the mountains and usually thought critical to the
colonization of the American West . Some of the first to travel the Oregon Trail were Christian missionaries , members of the Methodist Episcopal Church who
established the Methodist Mission in 1834 . Even though they did n't make many converts , they were impressed by the short amount of time needed to reach the
Pacific Coast . Rumors about how the sun always shone there and wheat grew as tall as a man attracted American settlers . American settlers began following the
trail in 1841 , with the first recorded colonist wagon traingroup being the 1843 `` Great Migration '' of about 900 colonists , led by Marcus Whitman . The
Provisional Government of Oregon was established by such colonists in 1843 , generally limited to the Willamette Valley . The Oregon Treaty of 1846 divided the
Oregon Country between Great Britain and the United States , mostly along the 49th parallel . The Territory of Oregon was established shortly afterwards , in
1848 , and over 12,000 American settlers made the journey there during the decade .
</item 5>

<item 6>
Homestead Acts
The filing fee was eighteen dollars ( or ten to temporarily hold a claim to the land ) . Immigrants , farmers without their own land , single women , and former
slaves could all qualify . The fundamental racial qualification was that one had to be a citizen , or have filed a declaration of intention to become a citizen
, and so the qualification changed over the years with the varying legal qualifications for citizenship . African - Americans became qualified with the passage
of the Fourteenth Amendment in 1868 . South Asians and East Asians who had been born in the United States became qualified with the decision of United States v.
Wong Kim Ark in 1898 , but little high - quality land remained available by that time . For immigrants the fundamental qualification was that they had to be
permitted to enter the country ( which was usually co-extensive with being allowed to file a declaration of intention to become a citizen ) . During the 1800s ,
the bulk of immigrants were from Europe , with immigrants from South Asia and East Asia being largely excluded , and ( voluntary ) immigrants from Africa were
permitted but uncommon .
</item 6>

<item 7>
Westward Expansion Trails
During the twenty - five years 1841 -- 1866 , 250,000 to 650,000 people `` pulled up stakes , '' and headed west along these trails . About one - third
immigrated to Oregon , one - third to California and one - third to Utah , Colorado , and Montana . Although it is often stated that the Northern trails began
in certain cities on the Missouri River , emigrants following any of the three trails typically left from one of three `` jumping off '' points on the Missouri
's steamboat serviced river ports : Independence , Missouri or Saint Joseph , Missouri , or Council Bluffs , Iowa . ( Once known as Kanesville , Iowa until 1852
; after river dredging in the early 1850s , the latter town at the Missouri - Platte confluence became the most common departure point since it was close in
proximity to the River Platte -- along which the eastern trails ascend to South Pass above Fort Laramie. ) The trails from these cities ( and several others )
converged in the mostly empty flatlands of central Nebraska near present - day Kearney , in the vicinity of Fort Kearney .
</item 7>

<item 8>
Westward Expansion Trails
Up to 50,000 people , or one - tenth of the emigrants who attempted the crossing continent , died during the trip , most from infectious disease such as cholera
, spread by poor sanitation : with thousands traveling along or near the same watercourses each summer , downstream travelers were susceptible to ingesting
upstream wastewater including bodily waste . Hostile confrontations with Native Americans , although often feared by the emigrants , were comparatively rare ,
prior to the American Civil War . Most emigrants traveled in large parties or `` trains '' of up to several hundred wagons led by a wagon master . In 1859 the
government published a guidebook written by Captain Randolph B. Marcy , called The Prairie Traveler , in order to help emigrants prepare for the journey. >
Santa Fe Trail ( edit ) Main article : Santa Fe Trail The Santa Fe Trail was a 19th - century transportation route through central North America that connected
Independence , Missouri with Santa Fe , New Mexico . Pioneered in 1821 by William Becknell , it served as a vital commercial highway until the introduction of
the railroad to Santa Fe in 1880 .
</item 8>

<item 9>
Homestead Acts
The Free Soil Party of 1848 -- 52 , and the new Republican Party after 1854 , demanded that the new lands opening up in the west be made available to
independent farmers , rather than wealthy planters who would develop it with the use of slaves forcing the yeomen farmers onto marginal lands . Southern
Democrats had continually fought ( and defeated ) previous homestead law proposals , as they feared free land would attract European immigrants and poor
Southern whites to the west . After the South seceded and their delegates left Congress in 1861 , the Republicans and other supporters from the upper South
passed a homestead act . The intent of the first Homestead Act , passed in 1862 , was to liberalize the homesteading requirements of the Preemption Act of 1841
. Its leading advocates were Andrew Johnson , George Henry Evans and Horace Greeley . The homestead was an area of public land in the West ( usually 160 acres
or 65 ha ) granted to any US citizen willing to settle on and farm the land for at least five years .
</item 9>

<item 10>
Some critics argue U.S. Homestead Act acreage limits reflected ignorance of Plains conditions; Hugh Nibley alleged the Oregon Lumber Company acquired much of
the land west of Portland through illegal claims. Yet a 1995 survey found most economists and economic historians rejected the claim that free-land policy
reduced national productive capacity. Canada adopted similar measures: Ontario’s conditional free-grant laws (1868) were extended, consolidated in 1913, and
repealed by 1961; the Dominion Lands
</item 10>

<item 11>
Homestead Acts
History ( edit ) Donation land claim Act of 1850 ( edit ) Main article : Donation Land Claim Act The Donation Land Claim Act allowed settlers to claim land in
the Oregon Territory , then including the modern states of Washington , Oregon , Idaho and parts of Wyoming . Settlers were able to claim 320 or 640 acres of
land for free between 1850 and 1854 , and then at a cost of $1.25 per acres until the law expired in 1855 . Homestead Act of 1862 ( edit ) Certificate of
homestead in Nebraska given under the Homestead Act , 1862 Wikisource has original text related to this article : Homestead Act ( 1862 ) The `` yeoman farmer ''
ideal of Jeffersonian democracy was still a powerful influence in American politics during the 1840 -- 1850s , with many politicians believing a homestead act
would help increase the number of `` virtuous yeomen '' .
</item 11>

<item 12>
Homestead Acts
The federal government charged royalties for extraction of these resources from public lands . On the other hand , homesteading schemes were generally pointless
for land containing `` locatable minerals , '' such as gold and silver , which could be controlled through mining claims under the Mining Act of 1872 , for
which the federal government did not charge royalties . The government developed no systematic method to evaluate claims under the homestead acts . Land offices
relied on affidavits from witnesses that the claimant had lived on the land for the required period of time and made the required improvements . In practice ,
some of these witnesses were bribed or otherwise colluded with the claimant . Although not necessarily fraud , it was common practice for the eligible children
of a large family to claim nearby land as soon as possible . After a few generations , a family could build up a sizable estate . The homesteads were criticized
as too small for the environmental conditions on the Great Plains ; a homesteader using 19th - century animal - powered tilling and harvesting could not have
cultivated the 1500 acres later recommended for dry land farming .
</item 12>

<item 13>
U.S. Homestead Acts offered public land to encourage settlement and farming; similar proposals by Northern Republicans had been blocked before the Civil War by
Southern Democrats. Settlers generally had to be household heads or at least 21, live on their land, build a home, improve and farm it for five years. Later
measures included the 1916 act granting up to 640 acres for ranching and New Deal subsistence homesteads. Intensive, ecologically unsuitable cultivation
contributed to severe
</item 13>

<item 14>
Westward Expansion Trails
After the end of the Mexican -- American War in 1849 , vast new American conquests again enticed mass immigration . Legislation like the Donation Land Claim Act
and significant events like the California Gold Rush further lured colonists to travel overland to the west . Two major wagon - based transportation networks ,
one typically starting in Missouri and the other in the Mexican province of Santa Fe de Nuevo México , served the majority of migrants during the era of
westward expansion . Three of the Missouri - based routes -- the Oregon , Mormon , and California Trails -- were collectively known as the Emigrant Trails .
Historians have estimated at least 500,000 emigrants used these three trails between 1843 and 1869 , and despite growing competition from transcontinental
railroads , some use even continued into the early 20th century . The major southern routes were the Santa Fe Trail , the Southern Emigrant Trail , and the Old
Spanish Trail , as well as its wagon road successor the Mormon Road , a southern spur of the California Trail used in the winter that also made use of the
western half of the Old Spanish Trail .
</item 14>

<item 15>
Homestead Acts
Any adult who had never taken up arms against the U.S. government could apply . Women and immigrants who had applied for citizenship were eligible . The 1866
Act explicitly included black Americans and encouraged them to participate , but rampant discrimination slowed black gains . Historian Michael Lanza argues that
while the 1866 law pack was not as beneficial as it might have been , it was part of the reason that by 1900 one fourth of all Southern black farmers owned
their own farms . Several additional laws were enacted in the latter half of the 19th and early 20th centuries . The Southern Homestead Act of 1866 sought to
address land ownership inequalities in the south during Reconstruction . The Timber Culture Act of 1873 granted land to a claimant who was required to plant
trees -- the tract could be added to an existing homestead claim and had no residency requirement . The Kinkaid Amendment of 1904 granted a full section ( 640
acres ) to new homesteaders settling in western Nebraska .
</item 15>

<item 16>
The 1862 Homestead Act offered eligible adults, including women, immigrants seeking citizenship, and formerly enslaved people, up to 160 acres for five years of
residence and improvement. From 1862–1934, 1.6 million claims distributed 270 million acres, though only about 40% succeeded. Later laws expanded acreage for
dry farming and ranching. Homesteading promoted independent farming and western settlement but faced criticism over inadequate acreage, fraud, environmental
damage, and land
</item 16>

<item 17>
Homestead Acts
Some scholars believe the acreage limits were reasonable when the act was written , but reveal that no one understood the physical conditions of the plains .
According to Hugh Nibley , much of the rain forest west of Portland , Oregon was acquired by the Oregon Lumber Company by illegal claims under the Act .
Nonetheless , in 1995 , a random survey of 178 members of the Economic History Association found that 70 percent of economists and 84 percent of economic
historians disagreed that `` Nineteenth - century U.S. land policy , which attempted to give away free land , probably represented a net drain on the productive
capacity of the country . '' Related Acts in other countries ( edit ) Canada ( edit ) Similar laws were passed in Canada : The Legislative Assembly of Ontario
passed The Free Grants and Homestead Act in 1868 , which introduced a conditional scheme to an existing free grant plan previously authorized by the Province of
Canada in The Public Lands Act of 1860 .
</item 17>

<item 18>
From 1830–1870, hundreds of thousands of migrants traveled overland westward, driven by religious persecution, economic opportunity, land, and the California
Gold Rush. Major routes included the Oregon, California, and Mormon Trails from Missouri and Illinois, plus southern routes such as the Santa Fe and Old Spanish
Trails. About 500,000 used the three principal emigrant trails by 1869; journeys were arduous and dangerous, with disease the leading killer. Railroads later
reduced trail
</item 18>

<item 19>
Westward Expansion Trails
Westward expansion trails - wikipedia Westward expansion trails Jump to : navigation , search This article needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( March 2013 ) ( Learn how and when to
remove this template message ) In the American Old West , overland trails were popular means of travel used by pioneers and immigrants throughout the 19th
century and especially between 1830 and 1870 as an alternative to sea and railroad transport . These immigrants began to settle various regions of North America
west of the Great Plains as part of the mass overland migrations of the mid-19th century . Settlers emigrating from the eastern United States were spurred by
various motives , among them religious persecution , economic incentives , and the prospect of new wealth and new freedoms in what was then a largely unspoiled
and unregulated country . By the 1840s , several popular and well - established routes had been blazed through the continental interior to destinations in the
far west , including the Oregon Trail , California Trail , and Mormon Trail .
</item 19>

<item 20>
Westward Expansion Trails
From their confluence there the combined trails followed in succession the Platte , North Platte , and Sweetwater rivers westward across the full widths of
Nebraska and Wyoming , and crossed the continental divide south of the Wind River Range through South Pass in southwestern Wyoming . The most common vehicle for
Oregon and California - bound settlers was a covered wagon pulled by a team of oxen or mules ( which were greatly preferred for their endurance and strength
over horses ) in the dry semi-arid terrain common to the high plains in the heat of summer . In later years , following the advice of Brigham Young , many
Mormon emigrants made the crossing to Utah with handcarts . For all emigrants , the scarcity of potable water and fuel for fires was a common brutal challenge
on the trip , which was exacerbated by the wide ranging temperature changes common to the mountain highlands and high plains where a daylight reading in the
eighties or nineties can drop precipitously to a frigid seeming nighttime temperature in the low 40s . In many treeless areas , buffalo chips were the most
common source of fuel .
</item 20>
=== END ITEM id=048090df034c8f14 ===

=== ITEM id=c9d691ab0c908e8d ===
Gold sentences and facts:
Sentence 0: Brunswick Golden Isles Airport (IATA: BQK, ICAO: KBQK, FAA LID: BQK) , previously known as Glynco Jetport, is a county-owned public-use airport located five nautical miles (9 km) north of the central business district of Brunswick, a city in Glynn County, Georgia, United States.
  Fact 0.0: Brunswick Golden Isles Airport has IATA code BQK.
  Fact 0.1: Brunswick Golden Isles Airport has ICAO code KBQK.
  Fact 0.2: Brunswick Golden Isles Airport has FAA LID BQK.
  Fact 0.3: Brunswick Golden Isles Airport was previously known as Glynco Jetport.
  Fact 0.4: Brunswick Golden Isles Airport is a county-owned public-use airport.
  Fact 0.5: Brunswick Golden Isles Airport is located five nautical miles (9 km) north of the central business district of Brunswick.
  Fact 0.6: Brunswick is a city in Glynn County, Georgia, United States.
Sentence 1: Lafayette Regional Airport (IATA: LFT, ICAO: KLFT, FAA LID: LFT) is a public airport two miles (4 km) southeast of Lafayette, in Lafayette Parish, Louisiana, United States.
  Fact 1.0: Lafayette Regional Airport has IATA code LFT.
  Fact 1.1: Lafayette Regional Airport has ICAO code KLFT.
  Fact 1.2: Lafayette Regional Airport has FAA LID LFT.
  Fact 1.3: Lafayette Regional Airport is a public airport.
  Fact 1.4: Lafayette Regional Airport is two miles (4 km) southeast of Lafayette.
  Fact 1.5: Lafayette Regional Airport is in Lafayette Parish, Louisiana, United States.

Retrieved items:
<item 1>
Atlantic Southeast Airlines Flight 2311
Atlantic Southeast Airlines Flight 2311 was a regularly scheduled commuter flight from Hartsfield–Jackson Atlanta International Airport to Glynco Jetport (since
renamed Brunswick Golden Isles Airport) in Brunswick, Georgia on April 5, 1991.

 The flight, operated using a twin-turboprop Embraer EMB 120 Brasilia, crashed just north of Brunswick while approaching the airport for landing.

 All 23 people aboard the plane were killed, including passengers Sonny Carter and John Tower.

 Four years later, another Embraer Brasilia of ASA crashed in the Georgia countryside in similar circumstances, with nine fatalities.
</item 1>

<item 2>
Brainerd Lakes Regional Airport
Brainerd Lakes Regional Airport (IATA: BRD, ICAO: KBRD, FAA LID: BRD) is a public use airport located three nautical miles (6 km) northeast of the central
business district of Brainerd, a city in Crow Wing County, Minnesota, United States.

 The airport is owned by the city and county.

 It is mostly used for general aviation but is also served by one commercial airline.
</item 2>

<item 3>
Raleigh Executive Jetport
Raleigh Exec: The Raleigh Executive Jetport @ Sanford-Lee County or Raleigh Exec Jetport at Sanford-Lee CountyFAA Airport Master Record for TTA (Form 5010 )
(ICAO: KTTA, FAA LID: TTA) is a public use airport located seven nautical miles (8 mi, 13 km) northeast of the central business district of Sanford, a city in
Lee County, North Carolina, United States.

 It is owned by the Sanford-Lee County Regional Airport Authority and was previously known as Sanford-Lee County Regional Airport.

 This airport is included in the National Plan of Integrated Airport Systems for 2011–2015, which categorized it as a "reliever airport" for Raleigh-Durham
International Airport.
</item 3>

<item 4>
GoJet Airlines
GoJet Airlines LLC is a company headquartered in Bridgeton, Missouri, United States.

 Wholly owned by Trans States Holdings, it has 1670 employees.

 It operates commuter feeder services under the United Express and Delta Connection names.

 Go Jet Airlines has crew bases at Lambert-Saint Louis International Airport, O'Hare International Airport, Denver International Airport, and Raleigh-Durham
International Airport.

 Flights are currently operated out of United's hubs at O'Hare International Airport and Denver International Airport, as well as Lambert-Saint Louis
International Airport.

 GoJet's Delta Connection flights currently operate out of Lambert-Saint Louis International Airport , Detroit Metropolitan Airport and Raleigh-Durham
International Airport.

 Its call sign "Lindbergh" is named after aviation pioneer Charles Lindbergh, who flew the "Spirit of St. Louis" solo across the Atlantic Ocean in 1927, the
first person to do so.
</item 4>

<item 5>
Brunswick Golden Isles Airport
Brunswick Golden Isles Airport (IATA: BQK, ICAO: KBQK, FAA LID: BQK) , previously known as Glynco Jetport, is a county-owned public-use airport located five
nautical miles (9 km) north of the central business district of Brunswick, a city in Glynn County, Georgia, United States.

 It is mostly used for general aviation, but is also served by one commercial airline.
</item 5>

<item 6>
Riverdale, Georgia
Riverdale is a city in Clayton County, Georgia, United States.

 The population was 15,134 at the 2010 census, up from 12,478 in 2000.

 Riverdale is a suburb just south of Hartsfield–Jackson Atlanta International Airport and is part of the Atlanta metropolitan area.
</item 6>

<item 7>
Wilmington International Airport
Wilmington International Airport (IATA: ILM, ICAO: KILM, FAA LID: ILM) is a public airport located just north of Wilmington, North Carolina, in unincorporated
Wrightsboro, Cape Fear Township, New Hanover County.
</item 7>

<item 8>
Brunswick–Altamaha canal
The Brunswick–Altamaha Canal was a 12-mile-long canal built to connect the Altamaha River to the city of Brunswick, Georgia at the Turtle River to transport
goods from Brunswick's port to areas farther north and inland.

 It included locks on both ends of the canal.

 The canal was originally proposed in 1798 and after two failed charters (1826 and 1830), construction was started in 1836 by Thomas Butler King.

 The project was estimated to cost $450,000.

 The canal was finished and opened in 1854; however, by that time the canal was obsolete because of new railroads.

 The canal was closed by 1860.

 The Columbian mammoth was discovered during the construction of the canal.
</item 8>

<item 9>
WXMK
WXMK (105.9 FM) is a radio station broadcasting a Hot Adult Contemporary format.

 Licensed to Dock Junction, Georgia, USA, the station serves the Brunswick area.

 Better known as Magic 105.9 "The Golden Isles Number 1 Hit Music Station."

 The station is currently owned by Golden Isles Broadcasting, LLC.
</item 9>

<item 10>
Wilmington Airport (Delaware)
Wilmington Airport (IATA: ILG) (also known as Wilmington/Philadelphia Regional Airport, New Castle County Airport, or New Castle Airport) is an airport located
in unincorporated New Castle County, Delaware near Wilmington, Delaware.

 Owned by the Delaware River and Bay Authority, it is five miles (8 km) south of Wilmington and about 30 miles (50 km) from Philadelphia.

 It is included in the Federal Aviation Administration (FAA) National Plan of Integrated Airport Systems for 2017–2021, in which it is categorized as a non-hub
primary commercial service facility.
</item 10>

<item 11>
College of Coastal Georgia
The College of Coastal Georgia (also known as CCGA) is a public college located at historical Brunswick, Georgia, United States and the surrounding historical
Golden Isles.

 The College was established in 1961 and opened in 1964, making it one of Georgia's newest state colleges.

 The college transitioned from a two-year community college into a four-year comprehensive institution and conferred its first baccalaureate degrees on May 7,
2011.
</item 11>

<item 12>
Brunswick Old Town Historic District
Brunswick Old Town Historic District is a historic district in Brunswick, Georgia.

 It was added to the National Register of Historic Places on April 26, 1979 and includes an area bounded by 1st Street, Bay Street, New Bay Street, H Street,
and Cochran Street (4th Ave. and G St., according to one source).

 Brunswick is one of Georgia's two deep-water ports and is the mainland city associated with the Golden Isles of Georgia, at the junction of I-95 and US 82.
</item 12>

<item 13>
Jekyll Island Airport
Jekyll Island Airport is a small general aviation airport located in Jekyll Island, GA.

 It is around 2 miles away from central Jekyll Island, GA.

 Due to its small runway size and the nearby Brunswick Golden Isles Airport, no commercial airlines fly there, but scenic tours of the island fly from there.

 The airport has 3 based aircraft, and around 74 aircraft operations a day.
</item 13>

<item 14>
Albany International Airport
Albany International Airport (IATA: ALB, ICAO: KALB, FAA LID: ALB) is a public airport seven miles (11 km) northwest of Albany, in Albany County, New York,
United States.

 It is owned by the Albany County Airport Authority.
</item 14>

<item 15>
Lea County Regional Airport
Lea County Regional Airport (IATA: HOB, ICAO: KHOB) (Lea County-Hobbs Airport) is four miles (6.4 km) west of Hobbs, in Lea County, New Mexico.

 The airport covers 898 acre and has three runways.

 It is an FAA certified commercial airport served by United Airlines' affiliate with daily regional flights.

 Lea County Regional Airport is the largest of the three airports owned and operated by Lea County Government.

 Lea County also owns and operated two general aviation airports in Lovington and Jal, New Mexico.
</item 15>

<item 16>
Pensacola International Airport
Pensacola International Airport (IATA: PNS, ICAO: KPNS, FAA LID: PNS) , formerly Pensacola Gulf Coast Regional Airport and Pensacola Regional Airport (Hagler
Field), is a public use airport three nautical miles (6 km) northeast of the central business district of Pensacola, in Escambia County, Florida, United States.

 It is owned by the City of Pensacola.

 Despite the name, this airport does not offer direct international flights.

 This airport is one of the five major airports in North Florida, others being: Northwest Florida Beaches International Airport, Destin-Fort Walton Beach
Airport Tallahassee International Airport, and Jacksonville International Airport.
</item 16>

<item 17>
Lafayette Regional Airport
Lafayette Regional Airport (IATA: LFT, ICAO: KLFT, FAA LID: LFT) is a public airport two miles (4 km) southeast of Lafayette, in Lafayette Parish, Louisiana,
United States.

 It is independently owned and operated.
</item 17>

<item 18>
Golden Isles of Georgia
The Golden Isles of Georgia are a group of four barrier islands and the mainland port city of Brunswick on the 100-mile-long coast of the U.S. state of Georgia
on the Atlantic Ocean.

 They include St. Simons Island, Sea Island, Jekyll Island, Little St. Simons Island, and Historic Brunswick.
</item 18>

<item 19>
Colonel's Island Railroad
In the late 1960s, the State of Georgia started an improvement project for the port at Brunswick, Georgia.

 In this project, the Colonel's Island Railroad (reporting mark CISD) was created as a part of the Georgia Ports Authority.

 The CISD operated 33 miles of track in and around the Brunswick area.

 In 1998, the railroad sold most of its assets and the Golden Isles Terminal Railroad began operating on the line.

 The Ports Authority retained ownership of the track, but the CISD was disbanded.
</item 19>

<item 20>
Atlanta South Regional Airport
Henry County Airport (FAA LID: KHMP) , is a public-use county airport located three nautical miles (6 km) west of the central business district of Hampton, a
city in Henry County, Georgia, United States.

 It was known as Clayton County Airport – Tara Field, which was the name still used by the Federal Aviation Administration (FAA) and the Georgia Department of
Transportation (GDOT) until approval of the Atlanta South Regional Airport name.

 The airport was renamed Atlanta South Regional Airport, which was approved by the airport board of commissioners in December 2011, and was approved by the GDOT
and the FAA before it went into effect.
</item 20>
=== END ITEM id=c9d691ab0c908e8d ===

=== ITEM id=903890246a01746d ===
Gold sentences and facts:
Sentence 0: A muscle relaxant is a drug that affects skeletal muscle function and decreases the muscle tone . It may be used to alleviate symptoms such as muscle spasms , pain , and hyperreflexia . The term `` muscle relaxant '' is used to refer to two major therapeutic groups : neuromuscular blockers and spasmolytics . Neuromuscular blockers act by interfering with transmission at the neuromuscular end plate and have no central nervous system ( CNS ) activity . They are often used during surgical procedures and in intensive care and emergency medicine to cause temporary paralysis . Spasmolytics , also known as `` centrally acting '' muscle relaxants , are used to alleviate musculoskeletal pain and spasms and to reduce spasticity in a variety of neurological conditions . While both neuromuscular blockers and spasmolytics are often grouped together as muscle relaxants , the term is commonly used to refer to spasmolytics only .
  Fact 0.0: A muscle relaxant is a drug that affects skeletal muscle function.
  Fact 0.1: A muscle relaxant decreases muscle tone.
  Fact 0.2: A muscle relaxant may be used to alleviate muscle spasms.
  Fact 0.3: A muscle relaxant may be used to alleviate pain.
  Fact 0.4: A muscle relaxant may be used to alleviate hyperreflexia.
  Fact 0.5: The term 'muscle relaxant' is used to refer to two major therapeutic groups.
  Fact 0.6: The two major therapeutic groups referred to by 'muscle relaxant' are neuromuscular blockers and spasmolytics.
  Fact 0.7: Neuromuscular blockers act by interfering with transmission at the neuromuscular end plate.
  Fact 0.8: Neuromuscular blockers have no central nervous system (CNS) activity.
  Fact 0.9: Neuromuscular blockers are often used during surgical procedures.
  Fact 0.10: Neuromuscular blockers are often used in intensive care and emergency medicine.
  Fact 0.11: Neuromuscular blockers are used to cause temporary paralysis.
  Fact 0.12: Spasmolytics are also known as 'centrally acting' muscle relaxants.
  Fact 0.13: Spasmolytics are used to alleviate musculoskeletal pain and spasms.
  Fact 0.14: Spasmolytics are used to reduce spasticity in a variety of neurological conditions.
  Fact 0.15: Neuromuscular blockers and spasmolytics are often grouped together as muscle relaxants.
  Fact 0.16: The term 'muscle relaxant' is commonly used to refer to spasmolytics only.

Retrieved items:
<item 1>
Muscle relaxant
Contents ( hide ) 1 History 2 Neuromuscular blockers 3 Spasmolytics 3.1 Terminology 3.2 Clinical use 3.3 Mechanism 4 Side effects 5 See also 6 References 7
External links History ( edit ) The earliest known use of muscle relaxant drugs was by natives of the Amazon Basin in South America who used poison - tipped
arrows that produced death by skeletal muscle paralysis . This was first documented in the 16th century , when European explorers encountered it . This poison ,
known today as curare , led to some of the earliest scientific studies in pharmacology . Its active ingredient , tubocurarine , as well as many synthetic
derivatives , played a significant role in scientific experiments to determine the function of acetylcholine in neuromuscular transmission . By 1943 ,
neuromuscular blocking drugs became established as muscle relaxants in the practice of anesthesia and surgery . The U.S. Food and Drug Administration ( FDA )
approved the use of carisoprodol in 1959 , metaxalone in August 1962 , and cyclobenzaprine in August 1977 .
</item 1>

<item 2>
Muscle relaxant
Baclofen is considered to be at least as effective as diazepam in reducing spasticity , and causes much less sedation . It acts as a GABA agonist at GABA
receptors in the brain and spinal cord , resulting in hyperpolarization of neurons expressing this receptor , most likely due to increased potassium ion
conductance . Baclofen also inhibits neural function presynaptically , by reducing calcium ion influx , and thereby reducing the release of excitatory
neurotransmitters in both the brain and spinal cord . It may also reduce pain in patients by inhibiting the release of substance P in the spinal cord , as well
. Clonidine and other imidazoline compounds have also been shown to reduce muscle spasms by their central nervous system activity . Tizanidine is perhaps the
most thoroughly studied clonidine analog , and is an agonist at α - adrenergic receptors , but reduces spasticity at doses that result in significantly less
hypotension than clonidine . Neurophysiologic studies show that it depresses excitatory feedback from muscles that would normally increase muscle tone ,
therefore minimizing spasticity .
</item 2>

<item 3>
Muscle relaxant
In general , muscle relaxants are not approved by FDA for long - term use . However , rheumatologists often prescribe cyclobenzaprine nightly on a daily basis
to increase stage 4 sleep . By increasing this sleep stage , patients feel more refreshed in the morning . Improving sleep is also beneficial for patients who
have fibromyalgia . Muscle relaxants such as tizanidine are prescribed in the treatment of tension headaches . Diazepam and carisoprodol are not recommended for
older adults , pregnant women , or people who suffer depression or for those with a history of drug or alcohol addiction . Mechanism ( edit ) Because of the
enhancement of inhibition in the CNS , most spasmolytic agents have the side effects of sedation , drowsiness and may cause dependence with long - term use .
Several of these agents also have abuse potential , and their prescription is strictly controlled . The benzodiazepines , such as diazepam , interact with the
GABA receptor in the central nervous system . While it can be used in patients with muscle spasm of almost any origin , it produces sedation in most individuals
at the doses required to reduce muscle tone .
</item 3>

<item 4>
Muscle relaxant
PMID 17909209 . ^ Jump up to : van Tulder MW , Touray T , Furlan AD , Solway S , Bouter LM ( 2003 ) . Van Tulder , Maurits W , ed . `` Muscle relaxants for
non-specific low back pain '' . Cochrane Database Syst Rev ( 2 ) : CD004252 . doi : 10.1002 / 14651858. CD004252 . PMID 12804507 . CS1 maint : Multiple names :
authors list ( link ) ^ Jump up to : Beebe FA , Barkin RL , Barkin S ( 2005 ) . `` A clinical and pharmacologic review of skeletal muscle relaxants for
musculoskeletal conditions '' . Am J Ther. 12 ( 2 ) : 151 -- 71 . doi : 10.1097 / 01. mjt. 0000134786.50087. d8 . PMID 15767833 . Jump up ^ See , S. ; Ginzburg
, R. ( Feb 2008 ) . `` Skeletal muscle relaxants '' .
</item 4>

<item 5>
Muscle relaxant
dantrolene ) , so this name is inaccurate . Most sources still use the term `` centrally acting muscle relaxant '' . According to MeSH , dantrolene is usually
classified as a centrally acting muscle relaxant . The World Health Organization , in its ATC , uses the term `` centrally acting agents '' , but adds a
distinct category of `` directly acting agents '' , for dantrolene . Use of this terminology dates back to at least 1973 . The term `` spasmolytic '' is also
considered a synonym for antispasmodic . Clinical use ( edit ) Spasmolytics such as carisoprodol , cyclobenzaprine , metaxalone , and methocarbamol are commonly
prescribed for low back pain or neck pain , fibromyalgia , tension headaches and myofascial pain syndrome . However , they are not recommended as first - line
agents ; in acute low back pain , they are not more effective than paracetamol or nonsteroidal anti-inflammatory drugs ( NSAIDs ) , and in fibromyalgia they are
not more effective than antidepressants .
</item 5>

<item 6>
Muscle relaxant
Other severe side effects include unusual or severe tiredness or weakness , as well as yellowing of the skin or the eyes . When baclofen is administered
intrathecally , it may cause CNS depression accompanied with cardiovascular collapse and respiratory failure . Tizanidine may lower blood pressure . This effect
can be controlled by administering a low dose at the beginning and increasing it gradually . See also ( edit ) Paralysis Quaternary ammonium muscle relaxants
Caroverine References ( edit ) Jump up ^ `` Definition of Muscle relaxant . '' MedicineNet.com . ( c ) 1996 -- 2007 . Retrieved on September 19 , 2007 . Jump up
^ `` muscle relaxant . '' mediLexicon . ( c ) 2007 . Retrieved on September 19 , 2007 . Jump up ^ `` Muscle relaxants . '' WebMD . Last Updated : February 15 ,
2006 . Retrieved on September 19 , 2007 . Jump up ^ `` Skeletal Muscle Relaxant ( Oral Route , Parenteral Route ) . '' Mayo Clinic .
</item 6>

<item 7>
Muscle relaxant
x . PMID 9928310 . Jump up ^ Young , R.R. , ed. ( 1994 ) . `` Symposium : Role of tizanidine in the treatment of spasticity '' . Neurology . 44 ( Suppl 9 ) : 1
. PMID 7970005 . Jump up ^ Bras H , Jankowska E , Noga B , Skoog B ( 1990 ) . `` Comparison of Effects of Various Types of NA and 5 - HT Agonists on
Transmission from Group II Muscle Afferents in the Cat '' . The European Journal of Neuroscience. 2 ( 12 ) : 1029 -- 39 . doi : 10.1111 / j. 1460 - 9568.1990.
tb00015. x . PMID 12106064 . Jump up ^ Jankowska E , Hammar I , Chojnicka B , Hedén CH ( 2000 ) . `` Effects of monoamines on interneurons in four spinal reflex
pathways from group I and / or group II muscle afferents '' .
</item 7>

<item 8>
Muscle relaxant
Mayo Clinic . Last Updated : April 1 , 2007 . Retrieved on September 19 , 2007 . ^ Jump up to : Miller , R.D. ( 1998 ) . `` Skeletal Muscle Relaxants '' . In
Katzung , B.G. Basic & Clinical Pharmacology ( 7th ed . ) . Appleton & Lange . pp. 434 -- 449 . ISBN 0 - 8385 - 0565 - 1 . Jump up ^ Bowman WC ( January 2006 )
. `` Neuromuscular block '' . Br. J. Pharmacol. 147 Suppl 1 : S277 -- 86 . doi : 10.1038 / sj. bjp. 0706404 . PMC 1760749 . PMID 16402115 . Jump up ^ `` Brief
History '' . Retrieved 2010 - 07 - 09 . Jump up ^ `` Brief History '' . Retrieved 2010 - 07 - 09 . Jump up ^ Craig , C.R. ; Stitzel , R.E.
</item 8>

<item 9>
Muscle relaxant
Chemical diagram of pancuronium , with red lines indicating the two acetylcholine `` molecules '' in the structure Spasmolytics ( edit ) Main article :
antispasmodic A view of the spinal cord and skeletal muscle showing the action of various muscle relaxants -- black lines ending in arrow heads represent
chemicals or actions that enhance the target of the lines , blue lines ending in squares represent chemicals or actions that inhibition the target of the line
The generation of the neuronal signals in motor neurons that cause muscle contractions are dependent on the balance of synaptic excitation and inhibition the
motor neuron receives . Spasmolytic agents generally work by either enhancing the level of inhibition , or reducing the level of excitation . Inhibition is
enhanced by mimicking or enhancing the actions of endogenous inhibitory substances , such as GABA . Terminology ( edit ) Because they may act at the level of
the cortex , brain stem or spinal cord , or all three areas , they have traditionally been referred to as `` centrally acting '' muscle relaxants . However , it
is now known not every agent in this class has CNS activity ( e.g. dantrolene ) , so this name is inaccurate .
</item 9>

<item 10>
Muscle relaxant
Jump up ^ Craig , C.R. ; Stitzel , R.E. ( 2003 ) . Modern Pharmacology with clinical applications . Lippincott Williams & Wilkins . p. 339 . ISBN 0 - 7817 -
3762 - 1 . Jump up ^ Dantrolene at the US National Library of Medicine Medical Subject Headings ( MeSH ) Jump up ^ `` M03B Muscle Relaxants , Centrally acting
agents '' . ATC / DDD Index . WHO Collaborating Centre for Drug Statistics Methodology . Jump up ^ `` M03CA01 Dantrolene '' . ATC / DDD Index . WHO
Collaborating Centre for Drug Statistics Methodology . Jump up ^ Ellis KO , Castellion AW , Honkomp LJ , Wessels FL , Carpenter JE , Halliday RP ( June 1973 ) .
`` Dantrolene , a direct acting skeletal muscle relaxant '' . J Pharm Sci. 62 ( 6 ) : 948 -- 51 . doi : 10.1002 / jps. 2600620619 .
</item 10>

<item 11>
Muscle relaxant
Febarbamate Meprobamate Phenprobamate Styramate Tybamate Benzodiazepines Bromazepam Diazepam Clonazepam Flunitrazepam Lorazepam Nitrazepam Temazepam Tetrazepam
Nonbenzodiazepines Eszopiclone Thienodiazepines Etizolam Quinazolines Methaqualone Anticholinergics ( Antimuscarinics ) Cyclobenzaprine Orphenadrine Other
Arbaclofen placarbil Baclofen Chlormezanone Chlorphenesin Chlorzoxazone Donepezil Eperisone Fenyramidol Flopropione Gabapentin GHB Inaperisone Lanperisone
Mephenesin Mephenoxalone Metaxalone Methocarbamol Phenibut Pregabalin Pridinol Promoxolane Quinine Silperisone Thiocolchicoside Tizanidine Tolperisone
Zoxazolamine Directly acting Dantrolene Pharmacology : major drug groups Gastrointestinal tract / metabolism ( A ) stomach acid Antacids H antagonists Proton
pump inhibitors Antiemetics Laxatives
</item 11>

<item 12>
Muscle relaxant
Eur. J. Neurosci. 12 ( 2 ) : 701 -- 14 . doi : 10.1046 / j. 1460 - 9568.2000. 00955. x . PMID 10712650 . Jump up ^ Young RR , Wiegner AW ( 1987 ) . ``
Spasticity '' . Clin. Orthop . Relat . Res. 219 : 50 -- 62 . PMID 3581584 . Jump up ^ `` The Effects of Muscle Relaxant Drugs Are Powerful '' . Retrieved 2010 -
07 - 09 . Jump up ^ `` Cyclobenzaprine - Oral '' . Retrieved 2010 - 07 - 09 . Jump up ^ `` Carisoprodolx '' . Retrieved 2010 - 07 - 09 . Jump up ^ `` Side
Effects of Metaxalone -- for the Consumer '' . Retrieved 2010 - 07 - 09 . Jump up ^ `` Precautions '' . Retrieved 2010 - 07 - 09 .
</item 12>

<item 13>
Muscle relaxant
Retrieved 2010 - 07 - 09 . External links ( edit ) Skeletal Muscle Relaxants at the US National Library of Medicine Medical Subject Headings ( MeSH ) Skeletal
muscle relaxants ( M03 ) Peripherally acting ( primarily antinicotinic , NMJ block ) Non-depolarizing Curare alkaloids Alcuronium Dimethyltubocurarine
Tubocurarine 4 ° ammonium agents ultra-short duration : Gantacurium short duration : Mivacurium Chandonium intermediate duration : Atracurium Cisatracurium
Fazadinium Rocuronium Vecuronium long duration : Doxacurium Dimethyltubocurarine Pancuronium Pipecuronium Laudexium Gallamine unsorted : Hexafluronium (
Hexafluorenium ) Depolarizing Choline derivatives : Suxamethonium ( Succinylcholine ) Polyalkylene derivatives : Hexamethonium ACh release inhibitors Botulinum
toxin Centrally acting Carbamic acid esters Carisoprodol Cyclarbamate Difebarbamate Febarbamate Meprobamate Phenprobamate Styramate Tybamate
</item 13>

<item 14>
Muscle relaxant
Muscle relaxant - wikipedia Muscle relaxant Jump to : navigation , search This article is about skeletal muscle relaxants . For information on smooth muscle
relaxants , see Antispasmodic . A muscle relaxant is a drug that affects skeletal muscle function and decreases the muscle tone . It may be used to alleviate
symptoms such as muscle spasms , pain , and hyperreflexia . The term `` muscle relaxant '' is used to refer to two major therapeutic groups : neuromuscular
blockers and spasmolytics . Neuromuscular blockers act by interfering with transmission at the neuromuscular end plate and have no central nervous system ( CNS
) activity . They are often used during surgical procedures and in intensive care and emergency medicine to cause temporary paralysis . Spasmolytics , also
known as `` centrally acting '' muscle relaxants , are used to alleviate musculoskeletal pain and spasms and to reduce spasticity in a variety of neurological
conditions . While both neuromuscular blockers and spasmolytics are often grouped together as muscle relaxants , the term is commonly used to refer to
spasmolytics only .
</item 14>

<item 15>
Muscle relaxant
Other common spasmolytic agents include : methocarbamol , carisoprodol , chlorzoxazone , cyclobenzaprine , gabapentin , metaxalone , and orphenadrine . Side
effects ( edit ) Muscle relaxants are very powerful drugs which may produce negative effects , including heart failure and paralysis . Patients most commonly
report sedation as the main adverse effect of muscle relaxants . Usually , people become less alert when they are under the effects of muscle relaxant drugs .
People are normally advised not to drive vehicles or operate heavy machinery while under muscle relaxants ' effects . Cyclobenzaprine produces confusion and
lethargy , as well as anticholinergic side effects . When taken in excess or in combination with other substances , it may also be toxic . While the body
adjusts to this medication , it is possible for patients to experience dry mouth , fatigue , lightheadedness , constipation or blurred vision . Some serious but
unlikely side effects may be experienced , including mental or mood changes , possible confusion and hallucinations , and difficulty urinating .
</item 15>

<item 16>
Muscle relaxant
Furthermore , several clinical trials indicate that tizanidine has a similar efficacy to other spasmolytic agents , such as diazepam and baclofen , with a
different spectrum of adverse effects . The hydantoin derivative dantrolene is a spasmolytic agent with a unique mechanism of action outside of the CNS . It
reduces skeletal muscle strength by inhibiting the excitation - contraction coupling in the muscle fiber . In normal muscle contraction , calcium is released
from the sarcoplasmic reticulum through the ryanodine receptor channel , which causes the tension - generating interaction of actin and myosin . Dantrolene
interferes with the release of calcium by binding to the ryanodine receptor and blocking the endogenous ligand ryanodine by competitive inhibition . Muscle that
contracts more rapidly is more sensitive to dantrolene than muscle that contracts slowly , although cardiac muscle and smooth muscle are depressed only slightly
, most likely because the release of calcium by their sarcoplasmic reticulum involves a slightly different process . Major adverse effects of dantrolene include
general muscle weakness , sedation , and occasionally hepatitis .
</item 16>

<item 17>
Muscle relaxant
( Feb 2008 ) . `` Skeletal muscle relaxants '' . Pharmacotherapy. 28 ( 2 ) : 207 -- 13 . doi : 10.1592 / phco. 28.2. 207 . PMID 18225966 . Jump up ^ `` When Are
Muscle Relaxers Prescribed For Arthritis Patients ? '' . Retrieved 2010 - 07 - 09 . Jump up ^ MedlinePlus Encyclopedia Tension Headache Jump up ^ `` Muscle
Relaxants '' . Retrieved 2010 - 07 - 09 . Jump up ^ Rang , H.P. ; Dale , M.M. ( 1991 ) . `` Drugs Used in Treating Motor Disorders '' . Pharmacology ( 2nd ed .
) . Churchill Livingston . pp. 684 -- 705 . ISBN 044304483X . Jump up ^ Standaert , D.G. ; Young , A.B. ( 2001 ) . `` Treatment Of Central Nervous System
Degerative Disorders '' . In Goodman , L.S.
</item 17>

<item 18>
Muscle relaxant
Nevertheless , some ( low - quality ) evidence suggests muscle relaxants can add benefit to treatment with NSAIDs . In general , no high - quality evidence
supports their use . No drug has been shown to be better than another , and all of them have adverse effects , particularly dizziness and drowsiness . Concerns
about possible abuse and interaction with other drugs , especially if increased sedation is a risk , further limit their use . A muscle relaxant is chosen based
on its adverse - effect profile , tolerability , and cost . Muscle relaxants ( according to one study ) were not advised for orthopedic conditions , but rather
for neurological conditions such as spasticity in cerebral palsy and multiple sclerosis . Dantrolene , although thought of primarily as a peripherally acting
agent , is associated with CNS effects , whereas baclofen activity is strictly associated with the CNS . Muscle relaxants are thought to be useful in painful
disorders based on the theory that pain induces spasm and spasm causes pain . However , considerable evidence contradicts this theory . In general , muscle
relaxants are not approved by FDA for long - term use .
</item 18>

<item 19>
Muscle relaxant
doi : 10.1002 / jps. 2600620619 . PMID 4712630 . Jump up ^ `` Dorlands Medical Dictionary : antispasmodic '' . ^ Jump up to : See S , Ginzburg R ( 2008 ) . ``
Choosing a skeletal muscle relaxant '' . Am Fam Physician. 78 ( 3 ) : 365 -- 370 . ISSN 0002 - 838X . PMID 18711953 . Jump up ^ Chou R , Qaseem A , Snow V , et
al. ( October 2007 ) . `` Diagnosis and treatment of low back pain : a joint clinical practice guideline from the American College of Physicians and the
American Pain Society '' . Ann . Intern . Med. 147 ( 7 ) : 478 -- 91 . doi : 10.7326 / 0003 - 4819 - 147 - 7 - 200710020 - 00006 . PMID 17909209 .
</item 19>

<item 20>
Muscle relaxant
Other skeletal muscle relaxants of that type used around the world come from a number of drug categories and other drugs used primarily for this indication
include orphenadrine ( anticholinergic ) , chlorzoxazone , tizanidine ( clonidine relative ) , diazepam , tetrazepam and other benzodiazepines , mephenoxalone ,
methocarbamol , dantrolene , baclofen , Drugs once but no longer or very rarely used to relax skeletal muscles include meprobamate , barbiturates , methaqualone
, glutethimide and the like ; some subcategories of opioids have muscle relaxant properties , and some are marketed in combination drugs with skeletal and / or
smooth muscle relaxants such as whole opium products , some ketobemidone , piritramide and fentanyl preparations and Equagesic . Neuromuscular blockers ( edit )
Detailed view of a neuromuscular junction : 1 . Presynaptic terminal 2 . Sarcolemma 3 . Synaptic vesicle 4 . Nicotinic acetylcholine receptor 5 .
</item 20>
=== END ITEM id=903890246a01746d ===

=== ITEM id=319e234dfbf5a1c2 ===
Gold sentences and facts:
Sentence 0: John H. Garabedian is an American radio personality and disc jockey born on December 20, 1941 (age 75).
  Fact 0.0: John H. Garabedian is an American radio personality.
  Fact 0.1: John H. Garabedian is an American disc jockey.
  Fact 0.2: John H. Garabedian was born on December 20, 1941.
  Fact 0.3: John H. Garabedian is age 75.
Sentence 1: Charles A. Agemian (July 22, 1909 – March 30, 1996) was an American banker who took early retirement from Chase Manhattan Bank, where he was executive vice president of operations, to become chairman and chief executive officer of the Hackensack Trust Co., which later was renamed Garden State National Bank.
  Fact 1.0: Charles A. Agemian was born July 22, 1909.
  Fact 1.1: Charles A. Agemian's life ended March 30, 1996.
  Fact 1.2: Charles A. Agemian was an American banker.
  Fact 1.3: Charles A. Agemian took early retirement from Chase Manhattan Bank.
  Fact 1.4: Charles A. Agemian was executive vice president of operations at Chase Manhattan Bank.
  Fact 1.5: Charles A. Agemian became chairman of the Hackensack Trust Co.
  Fact 1.6: Charles A. Agemian became chief executive officer of the Hackensack Trust Co.
  Fact 1.7: The Hackensack Trust Co. was later renamed Garden State National Bank.

Retrieved items:
<item 1>
Big Wilson
Big Wilson (born Malcolm John Wilson, Jr.; October 3, 1924 – October 5, 1989) was an American radio personality.

 He worked as a disc jockey at WNBC AM in New York City from the early 1960s until 1974 and moved to Miami in 1975 where he worked for WIOD and WCIX-TV.

 He was one of the last two hosts of the NBC network program Monitor.

 Prior to moving to NYC, Wilson and his wife Jody lived in a riverfront home in Rocky River, Ohio.

 He commuted to Cleveland where he was the leading radio personality for some years.

 Tim Conway and other well-known persons visited their home.
</item 1>

<item 2>
Jim Geraghty
Jim Geraghty is a conservative blogger and regular contributor to "National Review Online" and "National Review".

 In addition to writing columns for "National Review", Geraghty also blogs for National Review Online and is a former reporter for States News Service.
</item 2>

<item 3>
David Gold (talk radio host)
David Gold is an American conservative talk radio host.

 Gold, who has been a talk radio host since the mid-1970s, one of the first U.S. conservative talk radio hosts.

 His philosophy has been characterized as in the conservative/libertarian vein.
</item 3>

<item 4>
Dick Gordon (sports writer)
Charles Richards Gordon, known as Dick "Scoop" Gordon (January 15, 1911 – December 8, 2008), was an American sports journalist whose works were a regular
feature in venerable sports magazines like "The Sporting News", "Sports Illustrated", and "Baseball Digest".

 After earning his nickname "Scoop" in 1930 by reporting for "The Daily Princetonian" that golfing legend Bobby Jones would be retiring from active competition,
Gordon went on to a sports reporting career which ended in 2008.
</item 4>

<item 5>
Graph query row:
person: John H. Garabedian
profession: ['radio personality', 'disc jockey']
relationship: CREATED_BY
role: None
related_entity: Open House Party
</item 5>

<item 6>
M. G. Kelly
Gary Sinclair (born 1952 in Ada, Oklahoma), known professionally as Michael Gary “M.G.” Kelly and Machine Gun Kelly, is an American actor, disc jockey and radio
personality.

 In addition to hosting several radio programs over the years, Kelly has held several acting roles as a disc jockey; also, he has served as an offstage
announcer on two game shows.
</item 6>

<item 7>
Don Sherwood (DJ)
Don Sherwood (September 7, 1925 – November 6, 1983) was an American radio personality.

 He was a San Francisco, California, disc jockey during the 1950s and 1960s.

 Billed as "The World's Greatest Disc Jockey," Sherwood spent most of his career hosting a 6-9 a.m. weekday program on KSFO in San Francisco (560 kHz, 5000
watts), which was then owned by the singing cowboy actor Gene Autry.
</item 7>

<item 8>
Joey Bishop
Joseph Abraham Gottlieb (February 3, 1918 – October 17, 2007), known professionally as Joey Bishop, was an American entertainer who appeared on television as
early as 1948 and eventually starred in his own weekly comedy series playing a talk show host, then later hosted a late night talk show.

 He later became a member of the "Rat Pack" with Frank Sinatra, Peter Lawford, Sammy Davis, Jr., and Dean Martin.
</item 8>

<item 9>
Charles A. Agemian
Charles A. Agemian (July 22, 1909 – March 30, 1996) was an American banker who took early retirement from Chase Manhattan Bank, where he was executive vice
president of operations, to become chairman and chief executive officer of the Hackensack Trust Co., which later was renamed Garden State National Bank.
</item 9>

<item 10>
Dean Martin
Dean Martin (born Dino Paul Crocetti; June 7, 1917 – December 25, 1995) was an American singer, actor, comedian, and film producer.

 One of the most popular and enduring American entertainers of the mid-20th century, Martin was nicknamed the "King of Cool" for his seemingly effortless
charisma and self-assurance.
</item 10>

<item 11>
Howard R. Garis
Howard Roger Garis ((1873--) 25, 1873 – (1962--) 6, 1962 ) was an American author, best known for a series of books, published under his own name, that featured
the character of Uncle Wiggily Longears, an engaging elderly rabbit.

 Garis and his wife were possibly the most prolific children's authors of the early 20th century.

 Many of his books were illustrated by Lansing Campbell.
</item 11>

<item 12>
Jerry Garcia
Jerome John Garcia (August 1, 1942 – August 9, 1995) was an American singer-songwriter and guitarist, best known for his work as the lead guitarist and as a
vocalist with the band the Grateful Dead, which came to prominence during the counterculture era in the 1960s.

 Although he disavowed the role, Garcia was viewed by many as the leader or "spokesman" of the group.
</item 12>

<item 13>
Hagop Sandaldjian
Hagop Sandaldjian (1931–1990) was an Egyptian-born Armenian American musician and microminiature sculptor, best known for his tiny art pieces displayed at the
Museum of Jurassic Technology in Los Angeles, California.

 Sandaldjian's creations included a carving of Mount Ararat on a grain of rice; a crucifix in which a minute golden figure of Jesus hangs upon a cross made from
a bisected strand of Sandaldjian's own hair; and recreations of Disney figures (Snow White and the Seven Dwarfs or Mickey Mouse, for example) or historical
figures (such as Napoleon or Pope John Paul II) presented in the eye or on the tip of a needle.
</item 13>

<item 14>
John Garabedian
John H. Garabedian is an American radio personality and disc jockey born on December 20, 1941 (age 75).

 He is best known as the creator and former long-time host of "Open House Party".

 He has been involved in Massachusetts radio and television stations for over fifty years.

 Garabedian currently owns three homes, all in New England: one in Southborough, Massachusetts, another on Cape Cod, and a cabin-like home in Cabot, Vermont.
</item 14>

<item 15>
Radio personality
A radio personality (American English) or radio presenter (British English), commonly referred to as a "disc jockey" or "DJ" for short, is a person who has an
on-air position in radio broadcasting.

 A radio personality that hosts a radio show is also known as a radio host, and in India and Pakistan as a radio jockey.

 Radio personalities who introduce and play individual selections of recorded music are known as disc jockeys.

 The term has evolved to also describe a person who mixes a continuous flow of recorded music in real time.

 Broadcast radio personalities may include talk radio hosts, AM/FM radio show hosts, and satellite radio program hosts.

 Notable radio personalities include pop music radio hosts Martin Block, Alan Freed, Dick Clark, Delilah Luke, Ameen Sayani, Wolfman Jack, and Casey Kasem,
shock jocks such as Don Imus and Howard Stern, as well as sports talk hosts such as Mike Francesa and political talk hosts such as Rush Limbaugh.
</item 15>

<item 16>
Jimmy O'Neill (DJ)
James Franklin O'Neill (January 8, 1940 – January 11, 2013) was an American DJ and broadcaster who hosted the ABC television show "Shindig!

" from 1964-1966.

 O'Neill was owner of Pandora's Box, an influential Sunset Strip music venue in West Hollywood, California that was the center of the 1966 Sunset Strip curfew
riots.
</item 16>

<item 17>
Roger Garis
Roger (Carroll) Garis, ((1901--) 10, 1901 – (1967--) 30, 1967 ) was an American author known as a writer for magazines and the author of "The Outboard Boys"
series of books.

 Roger also wrote several books under pseudonyms for the Stratemeyer Syndicate, as his parents did (see My Father Was Uncle Wiggily for further details).
</item 17>

<item 18>
Edward Keonjian
Dr. Edward Keonjian (14 August 1909 – 6 September 1999) was a prominent engineer, an early leader in the field of low-power electronics, the father of
microelectronics.

 In 1954 Keonjian designed the world's first solar-powered, pocket-sized radio transmitter.

 In 1959 Keonjian designed the first prototype of integrated circuit.

 In 1963 he organized the world's first international symposium on low-power electronics.

 Later on Keonjian collaborated with NASA astronaut Neil Armstrong as chief of failure analysis on the Apollo 11 project.
</item 18>

<item 19>
Alan Young
Alan Young (born Angus Young; November 19, 1919 – May 19, 2016) was a British-born Canadian-American actor, voice actor, comedian and radio and television
host/personality who "TV Guide" called "The Charlie Chaplin of Television".

 He was best known for his role as naive Wilbur Post in the television comedy series "Mister Ed" (1961–1966).

 Young was also the voice of Disney's Scrooge McDuck for over thirty years, first in the Academy Award-nominated short film "Mickey's Christmas Carol" (1983)
and in various other films, TV series and video games until his death.

 During the 1940s and 1950s, he starred in his own variety/comedy sketch shows "The Alan Young Show" on radio and television, the latter gaining him two Emmy
Awards in 1951.

 He also appeared in a number of feature films, starting from 1946, including the 1960 film "The Time Machine" and from the 1980s gaining a new generation of
viewers appearing in numerous Walt Disney Productions films as both an actor and voice actor.
</item 19>

<item 20>
Marty Marsala
Marty Marsala (2 April 1909 – 27 April 1975) was an American jazz trumpeter born in Chicago, perhaps best known for working from 1926-1946 with his brother Joe
Marsala in a big band in New York City and Chicago.

 He had also toured with various artists, such as Chico Marx and Miff Mole, to name a few.

 During the 1940s Marsala was a celebrated West Coast jazz trumpeter, commuting back and forth from Chicago to San Francisco frequently.

 In various club settings Marsala shared stages with Earl Hines and Sidney Bechet.
</item 20>
=== END ITEM id=319e234dfbf5a1c2 ===
