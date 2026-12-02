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

=== ITEM id=3102c7a0d51bdf60 ===
Gold sentences and facts:
Sentence 0: In 1918 , Firestone Tire and Rubber Company of Canada was incorporated in Hamilton , Ontario and in 1922 , the first Canadian - made tire rolled off the line on September 15 . During the 1920s , Firestone produced the Oldfield tire , named for racing driver Barney Oldfield .
  Fact 0.0: Firestone Tire and Rubber Company of Canada was incorporated in 1918.
  Fact 0.1: Firestone Tire and Rubber Company of Canada was incorporated in Hamilton, Ontario.
  Fact 0.2: In 1922, the first Canadian-made tire rolled off the line on September 15.
  Fact 0.3: During the 1920s, Firestone produced the Oldfield tire.
  Fact 0.4: The Oldfield tire was named for racing driver Barney Oldfield.
Sentence 1: Bridgestone / Firestone also produces tires under the Fuzion brand name . Fuzion is a tire manufactured in China for Bridgestone / Firestone as a budget replacement tire .
  Fact 1.0: Bridgestone / Firestone also produces tires under the Fuzion brand name.
  Fact 1.1: Fuzion is a tire manufactured in China for Bridgestone / Firestone.
  Fact 1.2: Fuzion is a budget replacement tire.

Retrieved items:
<item 1>
Firestone Tire and Rubber Company
East Los Angeles College has proposed a new satellite campus at the site . In 1928 the company built a factory in Brentford , England , a longtime Art Deco
landmark on a major route into the city . This closed in 1979 . In 1936 the company opened a plant in Memphis , Tennessee . With a work force exceeding 3,000
employees , the Memphis plant was the largest tire manufacturer in the company 's worldwide operation . On July 1 , 1963 , the company celebrated the production
of 100 million tires in Memphis . The plant was closed in 1982 . During World War II the company was called on by the U.S. Government to make artillery shells ,
aluminum kegs for food transport and rubberized military products . Firestone ranked 55th among United States corporations in the value of World War II military
production contracts . In the 1940s , Firestone was given a defense contract to produce plastic helmet liners . While outproduced by Westinghouse Electric they
still made a fair amount for the M1 Helmet .
</item 1>

<item 2>
Firestone Tire and Rubber Company
Founded on August 3 , 1900 , the company initiated operations with 12 employees . Together , Firestone and Goodyear were the largest suppliers of automotive
tires in North America for over 75 years . In 1906 Henry Ford chose Firestone for Model T original equipment tires . In 1918 , Firestone Tire and Rubber Company
of Canada was incorporated in Hamilton , Ontario and in 1922 , the first Canadian - made tire rolled off the line on September 15 . During the 1920s , Firestone
produced the Oldfield tire , named for racing driver Barney Oldfield . In 1926 , the company opened one of the world 's biggest rubber plantations in Liberia ,
West Africa , spanning more than 1 million acres . 1926 was also the year that the company opened its first Firestone Complete Auto Care store ( Firestone
Complete Auto Care is a division of Firestone that offers automotive maintenance and repair ) . In 1927 , Henry Ford and tire maven Harvey Firestone took a trip
to Los Angeles to select locations for their new factories .
</item 2>

<item 3>
Ram Trucks
After Fiat S.p.A. acquired Chrysler LLC in 2009 , models of trucks and cargo vans were no longer designated as Dodge , but exclusively as Ram . A timeline of
these models can be found here . Automotive industry in the United States Automotive industry Economy of the United States Transportation in the United States
American vehicle manufacturers ( list ) AGCO Challenger Tractor Massey Ferguson AM General American Expedition Vehicles American Growler Amp Electric Vehicles
Anteros Coachworks Arcimoto Armour Group , Inc . ATK motorcycles Aurica Motors Autocar Blue Bird Boulder Electric Vehicle Brammo Brunton Stalker Caterpillar FCA
US Chrysler Dodge Jeep Ram CNH Industrial Case CE Case IH Commuter Cars Cushman Cummins Cycle - Scoot DeLorean Chenowth Racing Products Eagle Bus Environmental
Performance Vehicles Equus Elio Motors Faraday Future Fisker Inc . Ford Lincoln SVT General Dynamics Land Systems General Motors Buick Cadillac Chevrolet GMC
Gillig Glaval Bus GreenTech Harley - Davidson HDT Global Hennessey HME John Deere Karma Automotive Legacy Nikola Local Motors Lockheed Martin Lingenfelter Lenco
Industries Mack Trucks Millennium Luxury Coaches Morgan Olson Mosler Automotive MotoCzysz Motor Coach Industries Myers Motors Navistar International IC
</item 3>

<item 4>
Firestone Tire and Rubber Company
Retrieved 2007 - 03 - 21 . Jump up ^ Isidore , Chris ( May 21 , 2001 ) . `` Firestone severs ties to Ford '' . CNN . Jump up ^ NHTSA Recall Campaign 01T - 016
Q4 Vehicle Safety Recall Quarterly Report Information , January 25 , 2008 ( Amended March 26 , 2009 ) ( from the National Highway Traffic Safety Administration
) ^ Jump up to : Channel 2 Investigation Finds Recalled Tires for Sale , November 4 , 2013 Archived November 5 , 2013 , at the Wayback Machine . Jump up ^ ``
Firestone Jingle '' ( QuickTime ) . Firestone . Retrieved 2007 - 03 - 22 . External links ( edit ) Wikimedia Commons has media related to Firestone Tire and
Rubber Company .
</item 4>

<item 5>
Firestone Tire and Rubber Company
Friends say Ford wanted to be near the ocean and picked Long Beach and suggested Firestone go to South Gate , California . The tiny community southeast of
Downtown was mostly agriculture at the time and Firestone found 40 acres of beanfield to house his new manufacturing plant . Architects Curlett and Beelman
created a spectacular four - storey Italianate complex , with its own power plant and gorgeous polychrome murals by Gladding McBean depicting the tire and
rubber - making process . A year after the plant opened in 1928 it doubled in size . By 1954 , when they added the Corporal guided missile to their offerings ,
the plant was nearly a million square feet . The town grew around Firestone , they named the main boulevard through town after Harvey , and Los Angeles became
the number one tire market in the country . By the mid-1970s Ford and GM had massive layoffs as Firestone and other manufacturers opened new plants in non-union
locales like Wilson , North Carolina . After much downsizing the end came in 1980 when 1,300 workers were laid off and the plant closed .
</item 5>

<item 6>
Firestone Tire and Rubber Company
The combined Bridgestone / Firestone North American operations are now based in Nashville , Tennessee . In 2008 , the companies celebrated a 20 - year
anniversary of the merger , and changed the tire division name to Bridgestone Americas Tire Operations , LLC . In 2012 , Bridgestone Americas opened a $100
million technical center in Akron . Firestone tires used for the Indianapolis 500 race . Apart from tires , several companies and divisions operate with the
Firestone brand in its name . These companies include Firestone Building Products , LLC , Firestone Industrial Products , LLC , Firestone Complete Auto Care ,
Firestone Natural Rubber Company and Firestone Specialty Products . Firestone Building Products and Firestone Industrial Products are headquartered in
Indianapolis , Indiana and operate in 23 U.S. states and ten countries , with 11,000 employees worldwide . The company reports annual sales of more than $2.5
billion . In 1972 , Firestone received a ten - year import `` concession '' by the Kenyan government to secure Firestone 's investment in a domestic tire plant
, which gave it a virtual monopoly . This included both general price and foreign exchange controls .
</item 6>

<item 7>
Firestone Tire and Rubber Company
External links ( edit ) Wikimedia Commons has media related to Firestone Tire and Rubber Company . Official website Century of Progress from the Summit Memory
Project Bridgestone Corporation Subsidiaries Firestone Diversified Products Firestone Tire and Rubber Company Firestone - Apsley Rubber Company Products
Bridgestone Picnica Helmz Facilities Firestone Tyre Factory People Harvey Samuel Firestone Related Akron Firestone Non-Skids Bridgestone Arena Bridgestone
Museum of Art Bridgestone Open Firestone and Ford tire controversy Firestone Country Club International Labor Rights Forum v Firestone Tire and Rubber Co The
Voice of Firestone WGC - Bridgestone Invitational Automotive industry in the United States Automotive industry Economy of the United States Transportation in
the United States American vehicle manufacturers ( list ) AGCO Challenger Tractor Massey Ferguson AM General American Expedition Vehicles American Growler Amp
Electric Vehicles Anteros Coachworks Arcimoto Armour Group , Inc .
</item 7>

<item 8>
Firestone Tire and Rubber Company
Systems Trans Tech TranStar Racing Ultimaster VIA Motors Visionary Vehicles Wheego Electric Cars ZAP Zimmer Motorcars Foreign vehicle manufacturers with US
operations AB Volvo USA BMW US Manufacturing Company BYD Auto America Changan USA Daimler North America Daimler Trucks North America Thomas Freightliner Western
Star FAW Group USA Fiat USA FHI America Honda of America Acura Hyundai USA Isuzu America Kia Motors America Mazda America Mitsubishi Motors North America New
Flyer Industries ( 1 ) New Flyer NABI Motor Coach Industries Nissan USA Peugeot USA SAIC Motor USA Suzuki America Toyota Motor Sales , U.S.A. Lexus Scion
Volkswagen Group of America Wanxiang America Active factories BMW US Manufacturing Company Fiat Chrysler factories Ford factories General Motors factories Honda
of America factories Hyundai Motor Manufacturing Alabama Kia Motors Manufacturing Georgia Mercedes - Benz U.S. International Nissan North America Subaru of
Indiana Automotive , Inc . Tesla Factory Toyota Motor Engineering & Manufacturing North America Volkswagen Chattanooga Assembly Plant Components companies
Allison BorgWarner Caterpillar Cummins Delphi Detroit Diesel Ingersoll Rand Eaton Firestone Goodyear Nexteer Remy International Timken Torrington Visteon
Insurance and finance companies Allstate Ecompass Insurance Esurance Ally Financial Erie Insurance Group
</item 8>

<item 9>
Firestone Tire and Rubber Company
When the coverup was disclosed , the top management of the company was replaced as Firestone was severely damaged in reputation and economically . But a key
difference is that the Firestone 500 was used on passenger cars , which rarely rolled over with tire failure . NHTSA documented 41 deaths with the 500 , a
recall , involving seven million tires . The report went on to indicate that Ford also had been complicit , stating that The Ford Motor Company had instructed
Firestone to add a nylon ply to the tires it manufactured in Venezuela for additional strength and that Ford had made suspension changes to the Explorer model
available in Venezuela . Ford did not specify adding the nylon ply for U.S. - made Firestone tires nor did it change the Explorer suspension on U.S. models at
this time . Ford Explorer An abnormally high failure rate in Firestone 's Wilderness AT , Firestone ATX , and ATX II tires resulted in multiple lawsuits , as
well as an eventual mandatory recall . In 2001 Bridgestone / Firestone severed its ties to Ford citing a lack of trust .
</item 9>

<item 10>
Firestone Tire and Rubber Company
A service representative in Berkeley Heights , New Jersey . In late 1979 , Firestone brought in John Nevin , the ex-head of Zenith Electronics , as president to
save the hemorrhaging company from total collapse . It was more than a billion dollars in debt at the time , and losing 250 million dollars a year . Nevin
closed nine of the company 's seventeen manufacturing plants , including six in one day . He relocated the company from its ancestral home in Akron to Chicago .
He spun off non-tire related businesses , including the Firestone Country Club . It was considered a deliberate plan to boost the stock price , and it paid off
. In 1988 , after discussions with Pirelli , Nevin negotiated the sale of the company to the Japanese company Bridgestone . Bridgestone Corporation Japan was
able to buy the company for much less than it had been worth a decade and a half earlier . The combined Bridgestone / Firestone North American operations are
now based in Nashville , Tennessee .
</item 10>

<item 11>
Firestone Tire and Rubber Company
Willys Marathon Motor Works Marmon Roosevelt Marvel Motors Matbro Mercer Monaco Coach Muntz Car Company Oliver Farm Equipment Packard Peerless Motor Company
Pierce - Arrow Sebring Vanguard Sterling Trucks Studebaker Erskine Rockne Stutz Twentieth Century Motor Car Corporation United Defense VL White Wildfire Defunct
factories Brampton Assembly ( AMC ) Diamond - Star Motors Fiat Chrysler factories closed Ford factories closed General Motors factories closed NUMMI Packard
Automotive Plant Volkswagen Westmoreland Assembly Related topics AAA Chicago Auto Show Interstate Highway System National Highway Traffic Safety Administration
New York International Auto Show North American International Auto Show SAE International ( 1 ) Although New Flyer is Canadian , their Subsidiaries , NABI and
Motor Coach Industries , are headquartered in the U.S. ( 2 ) Former meaning the company is no longer in the automotive manufacturing business Portal Retrieved
from `` https://en.wikipedia.org/w/index.php?title=Firestone_Tire_and_Rubber_Company&oldid=806664689 '' Categories : 1900 establishments in Ohio American
companies established in 1900 Tire manufacturers Automotive companies of the United States Companies based in Akron , Ohio Manufacturing companies based in
Nashville , Tennessee Bridgestone U.S.
</item 11>

<item 12>
Firestone Tire and Rubber Company
Harvey Firestone had a friendship with Henry Ford . Firestone used this relationship to become the original equipment supplier of Ford Motor Company automobiles
, and was also active in the replacement market . In 1988 , the company was sold to the Japanese Bridgestone Corporation . Contents ( hide ) 1 History 1.1 Early
- to - mid-20th century 1.2 Restructuring and sale to Bridgestone 2 In motorsport 3 Corporate troubles 3.1 Great American streetcar scandal 3.2 Firestone 500
tread separation problem 3.3 Liberian rubber plantation 3.4 Ford Explorer rollover problem 4 Television advertisement jingle 5 Other brands 6 See also 7
References 8 External links History ( edit ) Early - to - mid-20th century ( edit ) The First Firestone store Firestone newspaper ad from 1919 , explaining the
benefits of their cord tire . Firestone was originally based in Akron , Ohio , also the hometown of its archrival , Goodyear Tire and Rubber Company , and
another two mid-sized competitors , General Tire and Rubber and BF Goodrich .
</item 12>

<item 13>
Firestone Tire and Rubber Company
ISBN 978 - 0 - 15 - 692620 - 1 . Jump up ^ `` A Global Dream '' . Bridgestone Americas . Retrieved 3 August 2013 . Jump up ^ `` History of Bridgestone /
Firestone '' . Bridgestone / Firestone Canada . 2009 . Archived from the original on 10 May 2010 . Jump up ^ Firestone 8000 Tire Order by Ford Ford Chooses
Firestone for Model T Jump up ^ Canada manufactures first Firestone tire Archived 2010 - 05 - 10 at the Wayback Machine . Firestone Canada Incorporated Jump up
^ Chris Nichols ( 2013 - 03 - 01 ) . `` DispL. A. Case # 52 : L.A. 's First Firestone Tire - Los Angeles Magazine '' . Lamag.com . Retrieved 2015 - 12 - 17 .
Jump up ^ Lost Memphis Firestone Tire & Rubber Company Jump up ^ Firestone Closings Jump up ^ Peck , Merton J.
</item 13>

<item 14>
Firestone Tire and Rubber Company
This included both general price and foreign exchange controls . When the 10 - year period came to an end in 1979 , Firestone retaliated by increasing
production , making entry less attractive . Headquarters eventually canceled expansion and failed negotiations lead to no further investments . In motorsport (
edit ) The 1911 Indianapolis 500 auto race was won by a car running Firestone tires . Firestone - shod cars won all editions of the race from 1920 to 1966 . The
company also provided tires to Formula One from 1950 to 1974 . Citing rising costs as the cause , Firestone announced its withdrawal from professional
motorsport in August 1974 with the exception of Formula 5000 and Formula One . The change was forecast to reduce Firestone 's annual race testing budget from
between $6 and $8 million dollars to around $500,000 . Shortly afterwards , Firestone extended this to a complete withdrawal by the end of the 1974 season . The
manufacturer returned in 1995 to the CART series with technical assistance from Bridgestone .
</item 14>

<item 15>
Firestone Tire and Rubber Company
Visteon Insurance and finance companies Allstate Ecompass Insurance Esurance Ally Financial Erie Insurance Group Farmers Insurance Group 21st Century Insurance
Farmers Insurance GM Financial GMAC Insurance Kemper Direct Progressive Safe Auto State Farm Design studios Calty Design Research Designworks By state
Massachusetts Former manufacturers ( 2 ) Coda FMC Defunct vehicle manufacturers Allis - Chalmers American Austin American LaFrance American Motors Hudson Essex
Terraplane Nash Rambler Armor Holdings Armored Motor Car Company Auburn Automobile Avanti Motor Corporation Avery BMC Carbon Motors Corporation Checker Motors
Corporation Commonwealth Cord Case CNH Global Duesenberg Durant Flint Locomobile Mason Rugby Star Excalibur FCA US Eagle Plymouth Street & Racing Technology (
still used as a trim for dodge vehicles ) Fiberfab Fitch Four Drive Fisker Automotive Fisker Coachbuild Force Protection Ford Continental Edsel Mercury General
Motors Cartercar Elmore GM Diesel Geo Hummer LaSalle Marquette McLaughlin Oakland Oldsmobile Pontiac Saturn Scripps - Booth Sheridan Viking Yellow Coach Green
Vehicles Grumman Henney International Harvester Jeffery Kaiser - Frazer Allstate Frazer Henry J Kaiser Willys Marathon Motor Works Marmon Roosevelt Marvel
Motors Matbro Mercer Monaco Coach Muntz Car Company
</item 15>

<item 16>
Firestone Tire and Rubber Company
Firestone tire and Rubber company - wikipedia Firestone tire and Rubber company Jump to : navigation , search Firestone Tire and Rubber Company Type Subsidiary
Industry Manufacturing Founded Akron , Ohio , United States ( August 3 , 1900 ; 117 years ago ( 1900 - 08 - 03 ) ) Founder Harvey Firestone Headquarters 200 4th
Ave S , Nashville , Tennessee , United States Area served Worldwide Key people Gordon Knapp ( CEO and President ) Bill Thompson ( COO ) Products Tires Revenue
US $ 2.09 billion ( 2004 ) Number of employees 40,000 Parent Bridgestone ( 1988 -- present ) Website firestone.com The Firestone Tire and Rubber Company is an
American tire company founded by Harvey Samuel Firestone in 1900 to supply pneumatic tires for wagons , buggies , and other forms of wheeled transportation
common in the era . Firestone soon saw the huge potential for marketing tires for automobiles . The company was a pioneer in the mass production of tires .
Harvey Firestone had a friendship with Henry Ford .
</item 16>

<item 17>
Firestone Tire and Rubber Company
Television advertisement jingle ( edit ) Early Firestone Advertisement Where the Rubber Meets the Road is an advertisement jingle that was frequently used in
the 1960s and 1970s , especially on televised sporting events . The jingle was sung by Don Rondo . Wherever wheels are rolling , No matter what the load , The
name that 's known is Firestone Where the rubber meets the road Other brands ( edit ) Bridgestone / Firestone also produces tires under the Fuzion brand name .
Fuzion is a tire manufactured in China for Bridgestone / Firestone as a budget replacement tire . Makes include the Fuzion UHP Sport A / S , SUV , and Touring .
See also ( edit ) Bridgestone Firestone - Apsley Rubber Company Formula One tires Tom Gegax IndyCar Series References ( edit ) Jump up ^ Newton , James ( June
1989 ) . Uncommon Friends : Life with Thomas Edison , Henry Ford , Harvey Firestone , Alexis Carrel , and Charles Lindbergh . Mariner Books . ISBN 978 - 0 - 15
- 692620 - 1 .
</item 17>

<item 18>
Firestone Tire and Rubber Company
The company 's ventures in Liberia have been the subject of considerable scrutiny and criticism , including a 2005 Alien Tort Claims Act case brought in
California by the International Labor Rights Fund and a 2014 investigative report by ProPublica entitled `` Firestone and the Warlord '' , and a PBS Frontline
documentary by the same name . Ford Explorer rollover problem ( edit ) Main article : Firestone and Ford tire controversy In 1996 , several state agencies in
Arizona began experiencing major issues with Firestone tires on Explorers . According to news reports , various agencies demanded new tires , and Firestone
conducted an investigation of the complaints , tested the tires and tried to assert that the tires had been abused or under - inflated . On September 6 , 2000 ,
in a statement before the U.S. Senate Appropriations Transportation subcommittee the president of the consumer advocacy group Public Citizen , Joan Claybrook ,
stated : ... There are a number of parallels between this recall in 2000 and the 1978 recall of the Firestone 500 ... there was a documented coverup by
Firestone of the 500 defect , spurred by the lack of a Firestone replacement tire .
</item 18>

<item 19>
Firestone Tire and Rubber Company
The manufacturer returned in 1995 to the CART series with technical assistance from Bridgestone . Goodyear retired after 1999 , thereby leaving Firestone as the
single supplier of the IndyCar Series as of 2017 . Corporate troubles ( edit ) A service manager explains periodic recommended engine part replacements . Great
American streetcar scandal ( edit ) In 1950 , Firestone along with General Motors and Standard Oil were charged and convicted of criminal conspiracy for their
part in the Great American streetcar scandal . The scandal included purchasing streetcar systems throughout the United States and dismantling and replacing them
with buses . Firestone 500 tread separation problem ( edit ) Radial tires were introduced to the U.S. market by rivals Goodrich and Michelin in the late 1960s ,
and Firestone lacked their own radial tire . The first radial tire developed and produced by Firestone was the ill - fated Firestone 500 Radial . Manufacturing
of the new tire was performed on equipment designed to manufacture bias - ply tires . During the 1970s , Firestone experienced major problems with the Firestone
500 radial .
</item 19>

<item 20>
Firestone Tire and Rubber Company
Corporal Missile In 1951 , Firestone was given the defense contract for the MGM - 5 Corporal missile . Firestone was given a total of US $ 6,888,796 for the
first 200 Missiles . This missile was known as the `` Embryo of the Army '' and was a surface - to - surface guided missile which could deliver a high -
explosive warhead up to 75 nautical miles ( 139 km ) . It was later modified to be able to carry a nuclear payload for use in the event of Cold War hostilities
in Eastern Europe . This missile was replaced in 1962 by the MGM - 29 Sergeant system . In 1961 , Firestone acquired the Dayton Tire division from the Dayco
Corporation . Restructuring and sale to Bridgestone ( edit ) Firestone Firehawk 700 195 / 55 R 15 ( 2017 ) Firestone operates a chain of repair shops which
perform maintenance on cars . A service representative in Berkeley Heights , New Jersey .
</item 20>
=== END ITEM id=3102c7a0d51bdf60 ===

=== ITEM id=311e7ae6c562c05a ===
Gold sentences and facts:
Sentence 0: Toshimitsu Deyama (出山利三 , Deyama Toshimitsu , born October 10, 1965 in Tateyama, Chiba) , known exclusively by his stage name Toshi, is a Japanese singer and songwriter.
  Fact 0.0: Toshimitsu Deyama was born October 10, 1965 in Tateyama, Chiba.
  Fact 0.1: Toshimitsu Deyama's Japanese name is 出山利三.
  Fact 0.2: Toshimitsu Deyama's name is also written as Deyama Toshimitsu.
  Fact 0.3: Toshimitsu Deyama is known exclusively by his stage name Toshi.
  Fact 0.4: Toshimitsu Deyama is a Japanese singer and songwriter.
Sentence 1:  He is best known as the lead vocalist and a co-founder of the heavy metal band X Japan, which disbanded in 1997.
  Fact 1.0: Toshimitsu Deyama is best known as the lead vocalist of the heavy metal band X Japan.
  Fact 1.1: Toshimitsu Deyama is a co-founder of X Japan.
  Fact 1.2: X Japan disbanded in 1997.
Sentence 2: Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.
  Fact 2.0: Warrel Dane was born March 7, 1969.
  Fact 2.1: Warrel Dane is the lead singer of the American power metal band Sanctuary.

Retrieved items:
<item 1>
Peter Wichers
Peter Wichers is best known as one of the founding members of Swedish melodic death metal band, Soilwork.

 From 1995 until late 2005, when he announced his departure from the band, he was known as the lead guitarist and also a songwriter, especially on their
"Stabbing the Drama" album., He rejoined Soilwork in 2008 and played on 2010s The Panic Broadcast and in June 2012 he quit Soilwork for the second time.

 After leaving Soilwork, he filled in for Adam Dutkiewicz when he was injured on Killswitch Engage's European tour.

 More recently, he has collaborated with singers from across the melodic death metal genre including Anders Fridén, former band mate Björn "Speed" Strid and
John Bush (vocalist of Anthrax) to make a CD much in the same style as "Roadrunner United", entitled "Nuclear Blast All-Stars".

 He also co-wrote Warrel Dane's solo record "Praises to the War Machine".
</item 1>

<item 2>
Daddy's Hands (band)
Daddy's Hands was a Canadian experimental rock band formed in Victoria, British Columbia, Canada, by singer/guitarist Dave Wenger, bassist Emily Bauslaugh,
drummer Jonah Fortune, and saxophonist Jonathan Pollard.

 Dave Wenger and Emily Bauslaugh had been involved in the British Columbian hardcore/emo scene before forming the band, being in bands M Blanket and Ache Hour
Credo, and the band Floragore respectively.

 Daddy's Hands has released two demo tapes, one EP and two full-length albums.

 The band gigged extensively in the 90s, even playing a radio show with Nardwuar.

 Despite achieving little commercial success, the band has been referred to as highly influential in the West Coast music scene.

 Lead singer Wenger, highly regarded by some critics, has been referred to as Montreal's Peter Laughner.
</item 2>

<item 3>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 3>

<item 4>
The Halo Method
The Halo Method Is an American rock supergroup, formed in 2012 in Hollywood, California.

 It consisted of guitarist Ben Moody (We Are the Fallen, ex-Evanescence), drummer Miles McPherson, vocalist Lukas Rossi (ex-Rock Star Supernova, ex-Daylight
Division) and bassist Josh Newell (ex-In This Moment).
</item 4>

<item 5>
Mastodon (band)
Mastodon is an American heavy metal band from Atlanta, Georgia.

 Formed in 2000, the group is composed of bassist Troy Sanders, guitarists Brent Hinds and Bill Kelliher, and drummer Brann Dailor, all of whom perform vocals
in studio (except Bill Kelliher).

 They all perform vocals at live shows.

 Their musical style features progressive concepts and unique instrumentation.

 Mastodon has released seven studio albums, as well as a number of other records.

 The band's debut album, "Remission", released in 2002, garnered significant critical acclaim for its unique sound.

 Mastodon's second full-length release, "Leviathan", is a concept album based on the novel "Moby-Dick" by Herman Melville.

 Three magazines awarded the record "Album of the Year" in 2004: "Revolver", "Kerrang!

" and "Terrorizer".
</item 5>

<item 6>
Dreaming Neon Black
Dreaming Neon Black is the third full-length album released by Seattle progressive metal band Nevermore, and was released through Century Media in 1999.

 Unlike its predecessor, "The Politics of Ecstasy", this album is very emotional and contains many slower, ballad-type songs.

 It is also notable that "Dreaming Neon Black" is a concept album of sorts.

 According to Nevermore's lead singer, Warrel Dane, "it's a very simple story about a man who slowly goes insane after losing a woman that he was very close to.

 Progressive levels of insanity are expressed in the songs, he goes through phases of denial and self-blame, blaming God, then denouncing God.

 The ending is a little...tragic, a little depressing.

 Shakesperian.

 Everybody dies, it's all happy."

, which may be based on an event in the life of Dane.

 Supposedly, his old girlfriend left him when she joined a religious cult and was never heard from again, and he began having nightmares of her crying out to
him as she drowned.

 This has been confirmed by Warrel himself in an older interview.
</item 6>

<item 7>
Toshi (musician)
Toshimitsu Deyama (出山利三 , Deyama Toshimitsu , born October 10, 1965 in Tateyama, Chiba) , known exclusively by his stage name Toshi, is a Japanese singer and
songwriter.

 He is best known as the lead vocalist and a co-founder of the heavy metal band X Japan, which disbanded in 1997.

 Toshi then went on to have an extensive solo career.

 In 2007, X Japan reunited and began an ongoing world tour in 2010.

 His distinctive, impassioned tenor vocals have been compared to those of Steve Perry.
</item 7>

<item 8>
The entries cover diverse rock and metal releases, bands, and songs. Highlights include Bad Brains’ acclaimed, genre-blending *I Against I* (1986); Patty
Griffin’s *Impossible Dream* (2004); and Elysia Crampton’s collaborative *Demon City* (2016). Mastodon’s *Leviathan* draws on *Moby-Dick*. Several entries focus
on Nevermore, Sanctuary, and Warrel Dane, including *Dreaming Neon Black*, *
</item 8>

<item 9>
Sanctuary (band)
Sanctuary is an American heavy metal band founded in Seattle in 1985.

 They split up in 1992, but reformed 18 years later.

 The band consists of Warrel Dane (vocals), Lenny Rutledge (guitar), Nick Cordle (guitar), George Hernandez (bass), and Dave Budbill (drums).

 To date, they have released four studio albums and one live EP.
</item 9>

<item 10>
Nevermore
Nevermore is an American progressive metal band from Seattle, Washington, United States.

 Formed in 1991, they are known to incorporate elements from various styles such as power metal, modern hard rock, classic heavy metal and technical thrash
metal.

 The band has been on hiatus since 2011, due to personal issues between the band members.

 In April 2015, lead singer Warrel Dane confirmed that Nevermore has not disbanded, and there is a possibility for them to continue in the next two years with
another album.
</item 10>

<item 11>
&quot;Happy&quot; in Galoshes
"Happy" in Galoshes is the second solo album by American rock singer Scott Weiland.

 Weiland, known for his roles as the lead singer in Stone Temple Pilots and Velvet Revolver, released his first album, "12 Bar Blues" in 1998.

 Ten years later, ""Happy" in Galoshes" served as the official follow-up.

 Two versions have been released, a single disc and double disc deluxe version—the deluxe edition offers a second disc of 10 extra tracks.

 The album was released November 25, 2008 on Weiland's own Softdrive Records.

 Produced by Doug Grean and Scott Weiland, with select tracks recorded by Steve Albini, the album features guest appearances by Paul Oakenfold and No Doubt
members Adrian Young, Tony Kanal, and Tom Dumont.

 Oakenfold appears on a cover of David Bowie's "Fame."

 Weiland has cited Bowie as one of his main influences.
</item 11>

<item 12>
Profiles cover rock and metal acts, musicians, albums, and songs. Candlelight Red’s “Demons” and *Reclamation* were produced by Sevendust’s Morgan Rose; Louis
XIV reunited after a 2009 breakup. Mazzy Star’s sparse “Into Dust” features acoustic guitar and violin. Other highlights include Assembly of Dust’s Reid
Genauer, American Hi-Fi’s pop-punk mix, Mastodon’s *Leviathan*, Pantera’s shift to groove metal, and
</item 12>

<item 13>
Zachary Throne
As a singer, Zachary has sung on many TV and radio jingles.

 He provided the singing voice for the character, "Mark Winkle" on the television series, "California Dreams" as well as the singing voice for the character,
"Greg Brady" in the films, "The Brady Bunch Movie" and "A Very Brady Sequel".

 Currently, he resides in Las Vegas, Nevada where he performs in many shows.

 From 2012-2014, he was the lead singer/lead guitar player/bass player for the Sin City Sinners, a group that also featured former Faster Pussycat guitarist and
co-founder Brent Muscat as well as Slash bass player, Todd Kerns.

 .

 With the group, he recorded two albums, "DIVEBAR Days Revisited" and "A Sinners Christmas 2", both released in 2013.
</item 13>

<item 14>
Alan Tudyk
Alan Wray Tudyk ( ; born March 16, 1971) is an American actor and voice actor known for his roles as Hoban "Wash" Washburne in the space western television
series "Firefly" and movie "Serenity", Alpha in the science fiction TV series "Dollhouse", Tucker McGee in "Tucker & Dale vs. Evil", Steve the Pirate in "", and
Wat in "A Knight's Tale".

 He also co-starred on the ABC sitcom "Suburgatory".

 Tudyk had a supporting role in the film "42" as baseball manager Ben Chapman and voiced roles in every Walt Disney Animation Studios film to date starting with
"Wreck-It Ralph".

 He has also featured in the web series "Con Man" and the films "" and "Rogue One: A Star Wars Story".
</item 14>

<item 15>
Nevermore (album)
Nevermore is the eponymous debut studio album by American heavy metal band Nevermore, released on February 14, 1995 by Century Media Records.

 It was singer Warrel Dane and bassist Jim Sheppard's first release after departing from their previous band, Sanctuary, in 1994.

 Having recruited drummer Van Williams and former Sanctuary touring guitarist Jeff Loomis, they formed the band Nevermore and began anew.
</item 15>

<item 16>
Into the Mirror Live
Into The Mirror Live / Black Reflections is live promotional EP of the band Sanctuary recorded on May 12, 1990 at The Country Club in Reseda, California, during
their "Into the Mirror Black" tour.

 Approximately 1000 CD copies of this were made and less than 500 were ever distributed to radio stations and record stores.

 Because of contractual problems with Epic Records, the full version was never released for public consumption.

 Epic Records destroyed 500+ copies of this CD.

 Warrel Dane has stated on several occasions that he has the master tapes and copyrights of the full show and intended to have it finally released.

 To date that has not happened.

 This CD has been heavily pirated over the years as a 2-on-1 CD with the Satan's Host "Metal From Hell" album on the notorious Reborn Classics record label.
</item 16>

<item 17>
Warrel Dane
Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.

 He is also known as the former lead singer of currently inactive progressive metal band Nevermore.

 He is a natural baritone, though he was known for his high-pitched vocals with Serpent's Knight and on the first two Sanctuary albums.

 Later in his career, Dane became more notable for his distinctively deep, dramatic voice.
</item 17>

<item 18>
Scott Weiland and the Wildabouts
Scott Weiland and the Wildabouts (sometimes billed simply as The Wildabouts) were a rock and roll band formed sometime around 2012 by former Stone Temple Pilots
and Velvet Revolver lead singer Scott Weiland, along with bassist Tommy Baker, guitarist Jeremy Brown, and multi-instrumentalist Doug Grean.

 The Wildabouts were marred with several roster changes (including the death of guitarist Jeremy Brown) and ultimately disbanded after Weiland's sudden death on
a tour bus in late 2015.
</item 18>

<item 19>
Dreaming Neon Black
This has been confirmed by Warrel himself in an older interview.

 The spoken word samples from the tracks "Ophidian" and "Forever" are from the Clive Barker movie, "Lord of Illusions".
</item 19>

<item 20>
Praises to the War Machine
Praises to the War Machine is the debut and only solo release/album by heavy metal vocalist Warrel Dane from Nevermore, released on April 25, 2008.

 The album was produced by Peter Wichers, who was tapped by Dane to work on the album while Wichers was still a member of Soilwork.

 After leaving that band in 2007, Wichers co-wrote the album with Dane and played on eight of its tracks.

 Soilwork drummer Dirk Verbeuren and former Himsa guitarist Matt Wicklund also played on the album.

 Nevermore guitarist Jeff Loomis and the band's touring guitarist at the time Chris Broderick make guest appearances, along with James Murphy, who had performed
on the Nevermore album "This Godless Endeavor".

 "Praises to the War Machine" includes two cover songs, The Sisters of Mercy's "Lucretia My Reflection" and "Patterns" by Paul Simon.

 Dane had previously covered a Simon song on Nevermore's album "Dead Heart in a Dead World".
</item 20>
=== END ITEM id=311e7ae6c562c05a ===

=== ITEM id=0d3591ef5dc563a9 ===
Gold sentences and facts:
Sentence 0: Chester Erskine (November 29, 1905 – April 7, 1986) was a Hollywood and Broadway director, writer, and producer.
  Fact 0.0: Chester Erskine was born on November 29, 1905.
  Fact 0.1: Chester Erskine died on April 7, 1986.
  Fact 0.2: Chester Erskine was a Hollywood and Broadway director.
  Fact 0.3: Chester Erskine was a Hollywood and Broadway writer.
  Fact 0.4: Chester Erskine was a Hollywood and Broadway producer.
Sentence 1: Sam Taylor (August 13, 1895, New York City – March 6, 1958, Santa Monica) was a film director, screenwriter, and producer, most active in the silent film era.
  Fact 1.0: Sam Taylor was born on August 13, 1895, in New York City.
  Fact 1.1: Sam Taylor died on March 6, 1958, in Santa Monica.
  Fact 1.2: Sam Taylor was a film director.
  Fact 1.3: Sam Taylor was a screenwriter.
  Fact 1.4: Sam Taylor was a film producer.
  Fact 1.5: Sam Taylor was most active in the silent film era.

Retrieved items:
<item 1>
Elmer Clifton
Elmer Clifton (March 14, 1890 – October 15, 1949) was an American writer, director and actor from the early silent days.

 A collaborator of D.W. Griffith, he appeared in "The Birth of a Nation" (1915) and "Intolerance" (1916) before giving up acting in 1917 to concentrate on work
behind the camera, with Griffith and Joseph Henabery as his mentors.

 His first feature-length solo effort as a director was "The Flame of Youth" with Jack Mulhall.
</item 1>

<item 2>
Clare Taylor
Clare Elizabeth Taylor MBE (born 22 May 1965) is an English sportswoman, the first woman to have played on a World Cup team in both cricket and football.

 She represented England at both cricket, as a member of the winning World Cup cricket team in 1993, and football (World Cup 1995).

 She was awarded the MBE in the Queen's Birthday Honours in 2000 for her services to women’s sport.

 Taylor attended Moor End High School and still has her name on the athletics records board.
</item 2>

<item 3>
Chester Erskine
Chester Erskine (November 29, 1905 – April 7, 1986) was a Hollywood and Broadway director, writer, and producer.
</item 3>

<item 4>
Sam Taylor (director)
Sam Taylor (August 13, 1895, New York City – March 6, 1958, Santa Monica) was a film director, screenwriter, and producer, most active in the silent film era.

 Taylor is best known for his comedic directorial work with Harold Lloyd and Mary Pickford, and also later worked with Laurel and Hardy.
</item 4>

<item 5>
Buford Abner
James Buford Abner (November 10, 1917 - November 19, 2011) was an American songwriter, musician and singer who worked during the early days of country music,
working in both secular and gospel country music genres.

 With his brother Merle Abner, his uncle Stacy Abner, George Hughes and Billy Carrier, he was a member of the Swanee River Boys.

 He was inducted into the Southern Gospel Music Association Hall of Fame in 2002 and the Atlanta Country Music Hall of Fame as a member of the Swanee River
Boys.
</item 5>

<item 6>
Edmund Mortimer (actor)
Edmund Mortimer (21 August 1874 – 21 May 1944) was an American actor and film director.

 He appeared in 251 films between 1913 and 1945.

 He also directed 23 films between 1918 and 1928.

 He was born in New York, New York and died in Los Angeles, California.
</item 6>

<item 7>
Kate McTell
Kate McTell (born Ruthy Kate Williams; August 22, 1911 – October 3, 1991) was an American blues musician and nurse from Jefferson County, Georgia.

 She is known primarily as the former wife of the blues musician Blind Willie McTell, whom she accompanied vocally on several recordings.

 She may have recorded as Ruby Glaze, but there is some uncertainty about whether she and Glaze were the same person, despite the fact that she claimed to be
Glaze.
</item 7>

<item 8>
Lord Cardross
Lord Cardross is a title in the Peerage of Scotland, since 1695 a subsidiary title of the earldom of Buchan.

 It was created in 1606 for John Erskine, 18th Earl of Mar, with remainder to his heirs male and assignees whatsoever and with the power to nominate his
successor.

 In 1617 he nominated his second son by his second wife, Henry Erskine, Master of Cardross, to be his successor in the lordship of Cardross.

 The Earl of Mar died in 1634 and was succeeded in the earldom of Mar by his son by his first wife, John, and in the lordship of Cardross by his grandson David
Erskine, the second Lord Cardross, the son of Henry, Master of Cardross, who had died in 1628.

 The second Lord was a supporter of The Engagement and was barred from sitting in Parliament in 1649.

 He was succeeded by his eldest son, the third Lord.

 He emigrated to North America to escape religious persecution and established a colony in what is now Carolina.
</item 8>

<item 9>
Mary Elizabeth Bliss
Mary Elizabeth "Betty" Taylor Bliss Dandridge, born Mary Elizabeth Taylor (April 20, 1824 – July 25, 1909), was the youngest of the three surviving daughters of
President Zachary Taylor (1849-1850) and Margaret Mackall Smith Taylor.
</item 9>

<item 10>
Bill Scott (author)
William Neville "Bill" Scott OAM (4 October 1923 – 22 December 2005) was an Australian author, folklorist, songwriter, poet and a collector of bush ballads and
Australian folk history.

 He has published anthologies of Australian bush songs, including the best selling book "The Complete Book of Australian Folklore" published in 1976.

 He was awarded the Order of Australia in 1992 for his contributions to folklore, folk music and Australian literature.

 He was considered a living treasure and his anthologies of songs and his donated collections continue his legacy.
</item 10>

<item 11>
William Farrar Smith
William Farrar Smith (February 17, 1824 – February 28, 1903), known as ‘Baldy’ Smith, was a Union general in the American Civil War, notable for attracting the
extremes of glory and blame.

 He was praised for his gallantry in the Seven Days Battles and the Battle of Antietam, but was demoted for insubordination after the disastrous defeat at the
Battle of Fredericksburg.

 As chief engineer of the Army of the Cumberland, he achieved recognition by restoring a supply line that saved that army from starvation and surrender, known
the “Cracker Line”, that helped Union troops to success in the Chattanooga Campaign in the autumn of 1863.

 Leading the first operation against Petersburg, Smith’s hesitation, possibly illness-related, cost the Union a prime opportunity for a quick end to the war,
and he was relieved of command.
</item 11>

<item 12>
Harry Sweet
Harry Sweet (October 2, 1901 – June 18, 1933) was an American actor, director and screenwriter.

 He appeared in 57 films between 1919 and 1932.

 He also directed 54 films between 1920 and 1933, including one Harry Langdon short, two of the Tay Garnett- penned comedies Stan Laurel made for Joe Rock, and
fifteen of the earliest entries in the Edgar Kennedy "Average Man" series.
</item 12>

<item 13>
Albert Sharpe
Albert Sharpe (15 April 1885 – 13 February 1970) was an Irish stage and film actor.

 His most famous roles were those of Darby O'Gill in Disney's "Darby O'Gill and the Little People" and as Finian McLonergan in the Original Broadway production
of the musical "Finian's Rainbow".

 (the film version, made in 1968, had Fred Astaire in the role.)

 On screen he played Fiona's father Andrew in the MGM musical Brigadoon.

 He was also a member of the Abbey Players.

 His last ten years were spent in retirement.

 He died in 1970 in Belfast at the age of 84.
</item 13>

<item 14>
Elizabeth Taylor
Dame Elizabeth Rosemond Taylor, DBE (February 27, 1932 – March 23, 2011) was a British-American actress, businesswoman, and humanitarian.

 She began her career as a child actress in the early 1940s, and was one of the most popular stars of classical Hollywood cinema in the 1950s.

 She continued her career successfully into the 1960s, and remained a well known public figure for the rest of her life.

 In 1999, the American Film Institute named her the seventh-greatest female screen legend.
</item 14>

<item 15>
Tommy Bell (footballer, born 1906)
Thomas Bell (9 November 1906 – 1983) was an English professional footballer born in Seaham Harbour.

 He could play at inside right, centre forward and right half and was a regular goalscorer throughout his professional career.
</item 15>

<item 16>
Jack Charlton
John Charlton, OBE, DL (born 8 May 1935) is an English former footballer and manager who played as a defender.

 He was part of the England team that won the 1966 World Cup.

 He is the elder brother of former Manchester United forward Bobby Charlton, who was also a teammate in England's World Cup final victory.

 He spent his entire club career with Leeds United from 1950 to 1973, helping the club to the Second Division title (1963–64), First Division title (1968–69),
FA Cup (1972), League Cup (1968), Charity Shield (1969), Inter-Cities Fairs Cup (1968 and 1971), as well as one other promotion from the Second Division
(1955–56) and five second-place finishes in the First Division, two FA Cup final defeats and one Inter-Cities Fairs Cup final defeat.

 His 629 league and 762 total competitive appearances are club records.

 In 2006, Leeds United supporters voted Charlton into the club's greatest ever XI.
</item 16>

<item 17>
Speedy West
Wesley Webb West (January 25, 1924 – November 15, 2003), better known as Speedy West, was an American pedal steel guitarist and record producer.

 He frequently played with Jimmy Bryant, both in their own duo and as part of the regular Capitol Records backing band for Tennessee Ernie Ford and many others.

 He also played on Loretta Lynn's first single.
</item 17>

<item 18>
John Alexander (footballer, born 1955)
John Alexander (born 5 October 1955) is an English former footballer who holds the post of club secretary at Manchester United.

 Born in Liverpool, Alexander began his football career with a club called Ulysses, before being picked up by Millwall, for whom he made his league debut in
1976.

 After scoring twice in 15 appearances over the course of two years with Millwall, he moved to Reading; he enjoyed greater success with Reading, scoring nine
goals in 25 games.

 In 1981, he joined Northampton Town, but spent just one season with them before retiring from football at the age of 26 in 1982.

 Upon retiring from football, Alexander got a job with the BBC, but he later returned to football as club secretary at Watford.

 In 2000, he took up the same post at Tottenham Hotspur, spending 10 years there before applying for the same job at Manchester United, where he would replace
the retiring Ken Ramsden.

 He took over at Manchester United on 1 July 2010.

 He is the uncle of Liverpool player Trent Alexander-Arnold.
</item 18>

<item 19>
Charlie Leatherbarrow
Charles Leatherbarrow (born Letherbarrow) (16 January 1870 – 26 December 1940) was an English professional footballer born in Banbury who played in the Football
League for Rotherham Town, Walsall Town Swifts and Small Heath.

 He played at inside right or centre forward.
</item 19>

<item 20>
Dick Herrick
The Very Rev Richard William Herrick (3 December 1913 - 5 May 1981) was an eminent Anglican priest in the 20th century.

 He was educated at King Edward VI School Retford and Leeds University and was initially a civil servant.

 He was ordained after a period of study at the College of the Resurrection, Mirfield in 1940.

 he held curacies at Duston and Portsea, Portsmouth before being appointed Vicar of St Michael’s, Northampton in 1947, a post he held for a decade.

 He was then a Canon Residentiary of Chelmsford Cathedral until 1978 when he was appointed Provost of Chelmsford.

 He died in post.
</item 20>
=== END ITEM id=0d3591ef5dc563a9 ===
