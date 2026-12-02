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

=== ITEM id=d7e987b5b0bf2f66 ===
Gold sentences and facts:
Sentence 0: Pennsylvania Route 145 (PA 145) is a 20.89 mi long north–south state highway in the Lehigh Valley area of eastern Pennsylvania.
  Fact 0.0: Pennsylvania Route 145 (PA 145) is a state highway.
  Fact 0.1: Pennsylvania Route 145 is 20.89 miles long.
  Fact 0.2: Pennsylvania Route 145 runs north-south.
  Fact 0.3: Pennsylvania Route 145 is in the Lehigh Valley area of eastern Pennsylvania.
Sentence 1:  MacArthur Road is a divided highway; between U.S. Route 22 (US 22) and Eberhart Road, it is six lanes wide with a Jersey barrier and jughandles while the remainder of the road a four-lane divided highway.
  Fact 1.0: MacArthur Road is a divided highway.
  Fact 1.1: Between U.S. Route 22 (US 22) and Eberhart Road, MacArthur Road is six lanes wide.
  Fact 1.2: Between U.S. Route 22 and Eberhart Road, MacArthur Road has a Jersey barrier.
  Fact 1.3: Between U.S. Route 22 and Eberhart Road, MacArthur Road has jughandles.
  Fact 1.4: The remainder of MacArthur Road is a four-lane divided highway.
Sentence 2:  Plastic water-filled barriers of the same general shape are also now commonly called Jersey barriers.
  Fact 2.0: Plastic water-filled barriers of the same general shape are also now commonly called Jersey barriers.

Retrieved items:
<item 1>
Toland, Pennsylvania
Toland is an unincorporated community in Cumberland County, Pennsylvania, United States.

 The very small village is located on Pine Grove Road, east of Mountain Creek Campground.

 Michaux State Forest, the site of Laurel Lake, Fuller Lake and Pine Grove Furnace State Park lie a few miles to the west near the intersection of Pine Grove
Road and PA route 233.

 Toland has a mailing address of Gardners Pennsylvania, because the size of the community doesn't warrant a post-office, nor an official incorporated name.

 What is now a sand pit operation was originally a clay bank mining operation that was the reason for the location of the village of Toland.

 Less than 50 people reside in the close-knit community, which was built for the clay bank company workers in the first quarter of the 20th century.

 The original community of Toland, Pennsylvania consisted of 11 duplex houses, built side by side along Pine Grove Road, with less than 0.17 of an acre of land
to each.

 Additional homes have been built since.

 When the community was originally built there was only a common well with a hand pump for all of the families to draw from.
</item 1>

<item 2>
Susquehanna and Tidewater Canal
A copy of a detailed survey blueprint of the entire canal system including structures and property ownership details was donated (date unknown) by the Safe
Harbor Water Power Corporation to Millersville University (assessed on 10/06/2016 in the MU Archives at Sp.

 Coll.

 Map 386.409748 S128 Folio).

 The survey consists of 67 pages, 98 x 30 cm.

 and is undated but the assumption is the original was created while the canal was in use.
</item 2>

<item 3>
Pennsylvania Canal (Delaware Division)
The Delaware Division of the Pennsylvania Canal, more commonly called the Delaware Canal, runs for 60 mi parallel to the right bank of the Delaware River from
the entry locks near the mouth of the Lehigh River and terminal end of the Lehigh Canal at Easton south to Bristol.

 At Easton, which today is the home of The National Canal Museum, the Delaware Canal also connected with the Morris Canal built to carry anthracite coal to
energy starved New Jersey industries.

 Later, with a crossing-lock constructed at New Hope, the New Hope 'outlet lock' (1847) connected by Cable Ferry to a feeder navigation/canal at Bull's Island
along the opposite shore from Lumberville, which ran over 22 mi south along the left bank through Trenton to Bordentown, the west end of the Delaware and
Raritan Canal (1834) to New York City via New Brunswick.

 as part of the solution to the United States' first energy crisis.
</item 3>

<item 4>
Jersey barrier
A Jersey barrier or Jersey wall is a modular concrete or plastic barrier employed to separate lanes of traffic.

 It is designed to minimize vehicle damage in cases of incidental contact while still preventing the crossover case of a head-on collision.

 Jersey barriers are also used to reroute traffic and protect pedestrians and workers during highway construction, as well as temporary and semi-permanent
protections against landborne attack such as suicide vehicle bombs.

 A Jersey barrier is also known in the western United States as K-rail, or K-wall, a term borrowed from the California Department of Transportation
specification for temporary concrete traffic barriers, or colloquially as a Jersey bump.

 Plastic water-filled barriers of the same general shape are also now commonly called Jersey barriers.
</item 4>

<item 5>
Duck Creek Aqueduct
Duck Creek Aqueduct, also known as the Metamora Aqueduct and Whitewater Canal Aqueduct, is a historic aqueduct carrying the Whitewater Canal over Duck Creek in
Metamora Township, Franklin County, Indiana.

 It is the only surviving covered wood aqueduct in the United States as such it is a form of covered bridge.

 It is a single-span Burr through truss aqueduct and measures approximately 90 feet long, 25 feet wide, and 25 feet deep.

 The original aqueduct was built between 1839 and 1843.

 The present structure was built in 1846, after the original aqueduct was washed out in a flood.

 It was strengthened in 1868, and repaired in 1901.

 After abandonment and deterioration, the Duck Creek Aqueduct was restored to its present appearance in 1946-1949.
</item 5>

<item 6>
Pennsylvania Route 145
Pennsylvania Route 145 (PA 145) is a 20.89 mi long north–south state highway in the Lehigh Valley area of eastern Pennsylvania.

 It connects Interstate 78 (I-78) and PA 309 in Lanark, Lehigh County to PA 248 in Weiders Crossing, Northampton County.

 PA 145 is the main north-south arterial into Allentown, the third-largest city in the state.

 The route enters the city on South 4th Street and follows multiple streets to downtown, where it follows the one-way pair of 6th Street northbound and 7th
Street southbound.

 North of Allentown in Whitehall Township, a seven-mile (11.2 km) portion of PA 145 is known as MacArthur Road, named in honor of General Douglas MacArthur.

 MacArthur Road is a divided highway; between U.S. Route 22 (US 22) and Eberhart Road, it is six lanes wide with a Jersey barrier and jughandles while the
remainder of the road a four-lane divided highway.

 MacArthur Road is the location of the main commercial center of the Lehigh Valley.
</item 6>

<item 7>
List of SEPTA Rapid transit stations
The Southeastern Pennsylvania Transportation Authority contains two major rapid transit lines; The Market–Frankford Line and the Broad Street Line, both of
which were inherited from the former Philadelphia Transportation Company, and originally built by the Philadelphia Rapid Transit Company.

 Both lines are officially part of the City Transit Division.

 It also includes the Norristown High Speed Line (Route 100) an interurban commuter rail line between Norristown, Pennsylvania and Upper Darby, Pennsylvania,
originally owned by the Philadelphia and Western Railroad, then acquired by the Philadelphia Suburban Transportation Company, which itself was originally the
Philadelphia and West Chester Traction Company.
</item 7>

<item 8>
White Water Landing (Dorney Park)
White Water Landing is a Shoot-the-Chutes ride at Dorney Park & Wildwater Kingdom amusement park in Allentown, Pennsylvania.

 It was built in 1992, 10 years after a sister park named Cedar Point Built a defunct flume using the same name: White Water Landing (Cedar Point).

 This ride is identical to Snake River Falls at Cedar Point in Sandusky, Ohio.

 It is located in the upper side near Hydra the Revenge.
</item 8>

<item 9>
Fisher Hill Reservoir
The Fisher Hill Reservoir and Gatehouse are a historic element of the public water supply for the Greater Boston area.

 The reservoir was located on Fisher Road between Hyslop and Channing Roads in Brookline, Massachusetts, and is now the site of Fisher Hill Reservoir Park.

 It was built in 1886-87 as an early component of the Boston Water Board's expansion of its high service system.

 The gatehouse may have been designed by Arthur Vinal, who also designed the high pumping station at Chestnut Hill Reservoir.

 It is a two-story Richardsonian Romanesque structure, with its first floor finished in stone and its second in brick.

 Brownstone trim is used on the windows and corner quoins, and the voussoirs which form the arches on the first floor.

 There are pipes to the reservoir and down to Chestnut Hill, and gates for controlling access to local the distribution network.

 The building was taken out of service in the 1950s.
</item 9>

<item 10>
Breadon Field
Breadon Field was a minor league ballpark in Whitehall Township, Pennsylvania, located on the east side of MacArthur Road, about 0.5 mile north of the U.S.
Route 22 interchange.
</item 10>

<item 11>
Outer barrier
The outer barrier, also known as the Long Island and New York City barrier islands, refers to the string of barrier islands that divide the lagoons south of
Long Island, New York from the Atlantic Ocean.

 These islands include Coney Island, Long Beach Barrier Island, Island Park, Jones Beach Island, Fire Island and Westhampton Island.

 The outer barrier extends 75 mi along the South Shore of Long Island, from Rockaway Beach on the New York City/Nassau County border from Long Beach Barrier
Islands' western edge, to Suffolk County's east end of Shinnecock Bay.
</item 11>

<item 12>
Beaver and Erie Canal
The Beaver and Erie Canal, also known as the Erie Extension Canal, was part of the Pennsylvania Canal system and consisted of three sections: the Beaver
Division, the Shenango Division, and the Conneaut Division.

 The canal ran 136 mi north–south near the western edge of the state from the Ohio River to Lake Erie through Beaver County, Lawrence County, Mercer County,
Crawford County, and Erie County, Pennsylvania.
</item 12>

<item 13>
Hanbys Corner, Delaware
Hanbys Corner is an unincorporated community in New Castle County, Delaware, United States.

 It is located at the intersection of Delaware Route 3 (Marsh Road) and Delaware Route 92 (Naamans Road), in Brandywine Hundred.

 The area is named for Richard G. Hanby, who first purchased the 125 acre parcel from the descendants of William Penn in 1753.

 His descendants included several notable figures in the local political scene including Samuel Winfield Hanby (1817-1892) who was elected as a State
Representative in 1874, Jacob Klose Hanby (1839-1932) who was Samuel's son and was elected State Representative in 1904, Robert Johnson Hanby (1834-1898), who
served in the 124th PA infantry during the Civil War and was elected State Senator in 1896, and Florence Wood Hanby (1870-1963), who was Robert's
daughter-in-law and was the first woman elected to the Delaware House of Representatives in 1924.

 In addition Wayne Hanby and James Hanby have both served as Justices of the Peace for New Castle County.
</item 13>

<item 14>
Raritan Water Power Canal
The Raritan Water Power Canal in Raritan, New Jersey was a three-mile long water power canal built during the early 1840s to power industries.

 The canal has been determined to be eligible for the National Register.

 The canal is included in Duke Island Park, as part of the Somerset County Park System.
</item 14>

<item 15>
Pennsylvania Canal (Delaware Division)
as part of the solution to the United States' first energy crisis.

 The Commonwealth of Pennsylvania built the Delaware canal to feed anthracite stone coal to energy-hungry Philadelphia as part of its transportation
infrastructure building plan known as the Main Line of Public Works—a legislative initiative creating a collection of self-reinforcing internal improvements to
commercial transportation capabilities.
</item 15>

<item 16>
Pennsylvania and Ohio Canal
The Pennsylvania and Ohio Canal, also known as the P & O Canal, the Cross Cut Canal and the Mahoning Canal was a shipping canal which operated from 1840 until
1877 (though the canal was completely abandoned by 1872).

 It was unique in that it served to connect canals in two states (the Ohio and Erie Canal in Ohio and the Beaver and Erie Canal in Pennsylvania) and was funded
by private interests.
</item 16>

<item 17>
Susquehanna and Tidewater Canal
The Susquehanna and Tidewater Canal between Wrightsville, Pennsylvania, and Havre de Grace, Maryland, at the head of Chesapeake Bay, provided an interstate
shipping alternative to 19th-century arks, rafts, and boats plying the difficult waters of the lower Susquehanna River.

 Built between 1836 and 1840, it ran 43 mi along the west bank of the river and rendered obsolete an older, shorter canal along the east bank.

 Of its total length, 30 mi were in Pennsylvania and 13 mi in Maryland.

 Though rivalry between Philadelphia, Pennsylvania, and Baltimore, Maryland, delayed its construction, the finished canal brought increased shipments of coal
and other raw materials to both cities from Pennsylvania's interior.

 Competition from railroads was a large factor in the canal's decline after 1855.

 Canal remnants, including a lock keeper's house, have been preserved in Maryland, and locks 12 and 15 have been preserved in Pennsylvania.
</item 17>

<item 18>
Pennsylvania Route 145
MacArthur Road is the location of the main commercial center of the Lehigh Valley.

 North of Eagle Point, PA 145 becomes a two-lane undivided road that parallels the Lehigh River, crossing the river into Northampton County at Treichlers.

 The route continues along the east bank of the river and passes through Walnutport before reaching its northern terminus.

 PA 145 is dedicated as the Battle of the Bulge Veterans Memorial Highway in honor of the veterans who fought in the Battle of the Bulge.
</item 18>

<item 19>
Broad Street Bridge (Rochester, New York)
Erie Canal: Second Genesee Aqueduct, also known as the Broad Street Aqueduct or Broad Street Bridge, is a historic stone aqueduct located at Rochester in Monroe
County, New York.

 It was constructed in 1836-1842 and originally carried the Erie Canal over the Genesee River.

 The overall length of the aqueduct including the wings and abutments is 800 ft .

 The aqueduct is 70 ft wide and has massive parapets on either side.

 It is one of four major aqueducts in the mid-19th century Erie Canal system.

 In 1927, a roadbed was added to carry automobile traffic and named Broad Street.

 It also carried a part of the Rochester Subway.
</item 19>

<item 20>
Ocean To Ocean Bridge
The Ocean To Ocean Bridge is a through truss bridge spanning the Colorado River in Yuma, Arizona.

 Built in 1915, it was the first highway crossing of the lower Colorado and is the earliest example of a through truss bridge in Arizona.

 It is also the only example of a Pennsylvania truss within Arizona.

 Originally the bridge carried the transcontinental Ocean-to-Ocean Highway and later carried its successor, US 80 until a new bridge was built to the west in
1956.

 Between 1988 and 2001, the bridge was closed to vehicular traffic and only traversable by pedestrians and bicyclists.

 After a major restoration, the bridge was rehabilitated and reopened to vehicular traffic in 2002, with a re-dedication by the Quechan nation and Yuma Crossing
National Heritage Area.
</item 20>
=== END ITEM id=d7e987b5b0bf2f66 ===

=== ITEM id=fe63b47dca3bf5f8 ===
Gold sentences and facts:
Sentence 0: At the federal level in the United States , legislation ( i.e. , `` statutes '' or `` statutory law '' ) consists exclusively of Acts passed by the Congress of the United States and its predecessor , the Continental Congress , that were either signed into law by the President or passed by Congress after a presidential veto .
  Fact 0.0: At the federal level in the United States, legislation consists exclusively of Acts.
  Fact 0.1: At the federal level in the United States, legislation is also called statutes or statutory law.
  Fact 0.2: Federal legislation in the United States consists exclusively of Acts passed by the Congress of the United States.
  Fact 0.3: Federal legislation in the United States consists exclusively of Acts passed by the Continental Congress, the predecessor of the Congress of the United States.
  Fact 0.4: Acts passed by the Congress of the United States or the Continental Congress were signed into law by the President.
  Fact 0.5: Acts passed by the Congress of the United States or the Continental Congress were passed by Congress after a presidential veto.

Retrieved items:
<item 1>
State legislature (United States)
Conference committees ( edit ) A conference committee is often empaneled to discuss the points of difference between the two houses ' versions of the same bill
, and tries to reach an agreement between them so that the identical bill can be passed by both houses . If an agreement is reached and if both houses adopt the
conference committee 's report , the bill is passed . If either house refuses to adopt the report of the conference committee , a motion may be made for further
conference . If a conference committee is unable to reach an agreement , it may be discharged , and a new conference committee may be appointed . Some highly
controversial bills may be referred to several different conference committees . If an agreement is never reached in conference prior to the end of the
legislative session , the bill is lost . When a bill has passed both houses in identical form , it is then ready for transmittal to the Governor . Presentation
to the governor ( edit ) Once a bill reaches the governor , he or she may sign it , which completes its enactment into law . From this point , the bill becomes
an act , and remains the law of the state unless repealed by legislative action , or overturned by a court decision .
</item 1>

<item 2>
State legislature (United States)
Post-committee ( edit ) Reports of committee ( edit ) After a committee has completed work on a bill , it reports the bill to the appropriate house during the
`` reports of committees '' in the daily order of business . Reported bills are immediately given a second reading . The houses do not vote on a bill at the
time it is reported ; however , reported bills are placed on the calendar for the next legislative day . This second reading is made by title only . The regular
calendar is a list of bills that have been favorably reported from committee and are ready for consideration by the membership of the entire house . Third
reading ( edit ) Regardless of how a bill is placed on the calendar , once the bill is considered and adopted , this is called the third reading . It is at this
third reading of the bill that the entire legislature gives consideration to its passage . At this time , the bill may be studied in detail , debated , amended
, and read at length before final passage . If the majority vote in favor of the bill , it is recorded as passed .
</item 2>

<item 3>
List of United States federal legislation
MacMillan Reference Books ( December 2003 ) ISBN 0 - 02 - 865749 - 7 References ( edit ) Jump up ^ See , e.g. , Act of Aug. 11 , 1790 , ch. 44 , 6 Stat. 3 Jump
up ^ About Bills , Resolutions , and Laws United States Congress House of Representatives Senate ( 114th ← 115th → 116th ) Lists of congressional lists Members
and leaders Members Current By length of service Freshmen Youngest members Resident Commissioner of Puerto Rico Delegates Senate Current by seniority Dean of
the Senate Former U.S. Senators living Earliest serving Earliest living Expelled or censured Classes Born outside the U.S. House Current by seniority Dean of
the House Former U.S. Representatives living Oldest living Earliest serving Expelled , censured ,
</item 3>

<item 4>
State legislature (United States)
If the majority vote in favor of the bill , it is recorded as passed . Transmission to second house ( edit ) A bill that is passed in one house is transmitted ,
along with a formal message , to the other house . If the bill is not reported from committee or is not considered by the full house , the bill is defeated .
The house of origin , upon return of its amended bill , may take any one of several courses of action . It may concur in the amendment by the adoption of a
motion to that effect ; then the bill , having been passed by both houses in identical form , is ready for enrollment . Another possibility is that the house of
origin may adopt a motion to non-concur in the amendment , at which point the bill dies . Finally , the house of origin may refuse to accept the amendment but
request that a conference committee be appointed . The other house usually agrees to the request , and the presiding officer of each house appoints members to
the conference committee .
</item 4>

<item 5>
List of United States federal legislation
Statutes at Large , starting at page 1282 . The Help America Vote Act of October 29 , 2002 , Pub. L. 107 -- 252 , 116 Stat. 1666 , was the 252nd Act of the
107th Congress . It can be found in volume 116 of the U.S. Statutes at Large , starting at page 1666 . Congress of the Confederation ( edit ) Main article :
Congress of the Confederation September 22 , 1783 : Confederation Congress Proclamation of 1783 April 23 , 1784 : Land Ordinance of 1784 May 21 , 1785 : Land
Ordinance of 1785 July 13 , 1787 : Ordinance of 1787 : The Northwest Territorial Government ( `` Northwest Ordinance '' ) United States Congress ( edit ) 1789
to 1901 : 1st through 56th Congresses ( edit ) Main article : List of United States federal legislation ,
</item 5>

<item 6>
List of United States federal legislation
List of United States federal legislation - wikipedia List of United States federal legislation Jump to : navigation , search This article includes a list of
references , but its sources remain unclear because it has insufficient inline citations . Please help to improve this article by introducing more precise
citations. ( April 2016 ) ( Learn how and when to remove this template message ) See also : Category : United States federal legislation This is a chronological
, but still incomplete , list of United States federal legislation . Congress has enacted approximately 200 -- 600 statutes during each of its 115 biennial
terms , so that more than 20,000 statutes have been enacted since 1789 . At the federal level in the United States , legislation ( i.e. , `` statutes '' or ``
statutory law '' ) consists exclusively of Acts passed by the Congress of the United States and its predecessor , the Continental Congress , that were either
signed into law by the President or passed by Congress after a presidential veto . Legislation is not the only source of regulations with the force of law .
However , most executive branch and Judicial Branch regulations must originate in a congressional grant of power .
</item 6>

<item 7>
State legislature (United States)
Upon introduction , a bill is usually read by its title only , constituting the first reading of the bill . Because a bill is usually read by title only , it is
important that the title give the members notice of the subject matter contained in the bill . Committees ( edit ) General information ( edit ) As with other
legislative bodies throughout the world , U.S. state legislatures operate mainly through committees when considering proposed bills . Thus , committee action is
probably the most important phase of the legislative process . Most bills can not be enacted into law until it has been referred to , acted upon by , and
returned from , a standing committee in each house . Reference to committee usually follows the first reading of the bill . Each committee is set up to consider
bills relating to a particular subject . Standing committees are charged with the important responsibility of examining bills and recommending action to the
Senate or House . Often on days when a legislature is not in session , the committees of each house meet and consider the bills that have been referred to them
to decide if the assigned bills should be reported for further action .
</item 7>

<item 8>
State legislature (United States)
Constitution . Under Article II , state legislatures choose the manner of appointing the state 's presidential electors . Formerly , state legislatures
appointed the U.S. Senators from their respective states until the ratification of the 17th Amendment in 1913 required the direct election of Senators by the
state 's voters . Lawmaking process ( edit ) Generally , the legislative bodies and their committees use either Mason 's Manual of Legislative Procedure or an
amended form thereof . During official meetings , a professional parliamentarian is available to ensure that legislation and accompanying discussion proceed as
orderly as possible without bias . Beginnings ( edit ) The lawmaking process begins with the introduction of a bill in either the House of Representatives or
the Senate . Bills may be introduced in either house , sometimes with the exception of bills increasing or decreasing revenue , which must originate in the
House of Representatives . The order of business in each house provides a proper time for the introduction of bills . Bills are usually assigned consecutive
numbers , given in the order of their introduction , to facilitate identification . Usually a bill can not become enacted until it has been read on a certain
number of days in each house .
</item 8>

<item 9>
List of United States federal legislation
This numbering is continuous across sessions of Congress and does not include acts relating to individuals , which are analogously given Private Law X-Y
designations . ( From 1901 to 1957 , the Statutes at Large listed both a chapter and a Public / Private number for each act ) See examples below. There are many
laws . Examples ( edit ) The Militia Act of 1862 of July 17 , 1862 , Sess. 2 , ch. 201 , was the 201st Act of the second session of the 37th Congress . The
National Banking Act of February 25 , 1863 , Sess. 3 , ch. 58 , was the 58th Act of the third session of the 37th Congress . The Global Anti-Semitism Review Act
of 2004 of October 16 , 2004 , Pub. L. 108 -- 332 , 118 Stat. 1282 , was the 332nd Act of Congress ( statute ) passed in the 108th Congress . It can be found in
volume 118 of the U.S. Statutes at Large , starting at page 1282 .
</item 9>

<item 10>
State legislature (United States)
For most bills , the recommendations of the committee are followed , although either house is free to accept or reject the action of the committee . Bills
reported favorably by a committee may be placed on a regular calendar ( the agenda of the deliberative body ) . Most of the work of the legislature is done by
committees . The legislature as a whole relies on its committees to report out only those bills deserving the consideration of the entire house . Through
standing committees , each bill is addressed by a group of members who have special knowledge of its subject . Some members of the legislature have expert
knowledge of particular subjects of legislation , and these members are usually placed on committees to take full advantage of this specialized knowledge . For
this reason , the legislature often accepts the final recommendations of its standing committees . As has been noted , however , the legislature does not
completely abdicate its responsibility for the consideration of pending bills . If the need arises , the members of either house can force a committee to take
action on a bill , or they can ignore the committee 's recommendations .
</item 10>

<item 11>
State legislature (United States)
For a list of US state legislatures , see List of United States state legislatures . This article is part of a series on the Politics of the United States of
America Federal Government ( show ) Constitution of the United States Law Taxation Legislature ( show ) United States Congress House of Representatives Speaker
Paul Ryan ( R ) Majority Leader Kevin McCarthy ( R ) Minority Leader Nancy Pelosi ( D ) Congressional districts United States Senate President Mike Pence ( R )
President Pro Tempore Orrin Hatch ( R ) President Pro Tempore Emeritus Patrick Leahy ( D ) Majority Leader Mitch McConnell ( R ) Minority Leader Chuck Schumer (
D ) Executive ( show ) President of the United States Donald Trump ( R ) Vice President of the United States Mike Pence ( R ) Cabinet Federal agencies Executive
Office Judiciary ( show ) Supreme Court of the United States Chief Justice John Roberts Kennedy Thomas Ginsburg Breyer Alito Sotomayor Kagan Gorsuch Courts of
Appeals District Courts ( list ) Other tribunals Elections ( show ) Presidential elections Midterm elections Off - year elections Political parties ( show )
Democratic Republican Third parties Federalism ( show ) State Government Governors Legislatures ( List ) State courts Local government Other countries Atlas A
state legislature in the United States is the legislative body of any of the 50 U.S.
</item 11>

<item 12>
State legislature (United States)
If the governor does not approve of the bill , he or she may veto it . In the event of a veto , the governor returns the bill to the house in which it
originated , with a message explaining his or her objections and suggesting any amendments ( if applicable ) which might remove those objections . The bill is
then reconsidered , and if a simple majority of the members of both houses agrees to the proposed executive amendments , it is returned to the Governor , as he
or she revised it , for his or her signature . On the other hand , a simple majority of the members of each house can choose to approve a vetoed bill precisely
as the Legislature originally passed it , in which case it becomes a law over the governor 's veto . This is in contrast to the practice in most states and the
federal government , which require a two - thirds majority in both houses to override a governor 's veto . If the Governor fails to return a bill to the
legislative house in which it originated within a specified number of days after it was presented to him or her , it becomes a law without their signature .
</item 12>

<item 13>
List of United States federal legislation
However , most executive branch and Judicial Branch regulations must originate in a congressional grant of power . See also : Executive orders of the President
; regulations of Executive branch departments and administrative agencies ; and the procedural rules of the federal courts . Contents ( hide ) 1 Publication of
the law 1.1 Statutes at Large ( Stat . ) 1.2 Sessions ( Sess . ) and Chapters ( ch . ) 1.3 Public laws 1.4 Examples 2 Congress of the Confederation 3 United
States Congress 3.1 1789 to 1901 : 1st through 56th Congresses 3.2 1901 to 2001 : 57th through 106th Congresses 3.3 2001 to present : 107th and subsequent
Congresses 4 See also 5 Sources 6 References Publication of the law ( edit ) Statutes at Large ( Stat. . ) ( edit ) Acts of Congress are published in the United
States Statutes at Large .
</item 13>

<item 14>
List of United States federal legislation
1789 - 1901 1901 to 2001 : 57th through 106th Congresses ( edit ) Main article : List of United States federal legislation , 1901 - 2001 2001 to present : 107th
and subsequent Congresses ( edit ) Main article : List of United States federal legislation , 2001 - present See also ( edit ) Authorization bill Appropriations
bill ( United States ) List of sources of law in the United States List of Uniform Acts ( United States ) Lists by subject Agriculture : United States
Department of Agriculture # Related legislation Civil Rights : Civil Rights Act ( disambiguation ) Defense : United States Department of Defense # Related
legislation Drugs : Office of National Drug Control Policy # Legislation and executive orders Energy : United States Department of Energy # Related legislation
and Energy law # Federal laws Health and Human Services : United States Department of Health and Human Services # Related legislation Judiciary : Judiciary Act
( disambiguation ) Labor : United States Department of Labor # Related legislation Slavery : Slave Trade Acts Social Security : List of Social Security
legislation ( United States ) Taxation : List of tariffs , Template : US tax acts ,
</item 14>

<item 15>
President of the United States
Take no action on the legislation within the above timeframe -- the bill becomes law , as if the president had signed it , unless Congress is adjourned at the
time , in which case it does not become law ( a pocket veto ) . In 1996 , Congress attempted to enhance the president 's veto power with the Line Item Veto Act
. The legislation empowered the president to sign any spending bill into law while simultaneously striking certain spending items within the bill , particularly
any new spending , any amount of discretionary spending , or any new limited tax benefit . Congress could then repass that particular item . If the president
then vetoed the new legislation , Congress could override the veto by its ordinary means , a two - thirds vote in both houses . In Clinton v. City of New York ,
524 U.S. 417 ( 1998 ) , the U.S. Supreme Court ruled such a legislative alteration of the veto power to be unconstitutional .
</item 15>

<item 16>
National Flood Insurance Program
National flood insurance program - wikipedia National flood insurance program Jump to : navigation , search Not to be confused with National Fire Protection
Association . `` NFIP '' redirects here . For the National Foundation for Infantile Paralysis , see March of Dimes . The National Flood Insurance Program ( NFIP
) is a program created by the Congress of the United States in 1968 through the National Flood Insurance Act of 1968 ( P.L. 90 - 448 ) . The program enables
property owners in participating communities to purchase insurance protection , administered by the government , against losses from flooding , and requires
flood insurance for all loans or lines of credit that are secured by existing buildings , manufactured homes , or buildings under construction , that are
located in a community that participates in the NFIP . This NFIP is designed to provide an insurance alternative to disaster assistance to meet the escalating
costs of repairing damage to buildings and their contents caused by floods . As of August 2017 , the program insured about 5 million homes ( down from about 5.5
million homes in April 2010 ) , the majority of which are in Texas and Florida .
</item 16>

<item 17>
State legislature (United States)
The bills that reach the Governor less than a specified number of days before the end of the session may be approved by him or her within ten days after
adjournment . The bills not approved within that time do not become law . This is known as a `` pocket veto '' . This is the most conclusive form of veto , for
the Legislature ( having adjourned ) has no chance to reconsider the vetoed measure . Constitutional amendments ( edit ) Sometimes what the legislature wishes
to accomplish can not be done simply by the passage of a bill , but rather requires amending the state constitution . Each state has specified steps intended to
make it difficult to alter the constitution without the sufficient support of either the legislature , or the people , or both . Aspects of the career of the
state legislator ( edit ) In most states , a new state legislature convenes in January of the odd - numbered year after the election of members to the larger
chamber . The period during which the legislature remains in session varies .
</item 17>

<item 18>
List of United States federal legislation
memoirs Media C - SPAN Congressional Quarterly The Hill Politico Roll Call Offices , employees , services , and the Capitol Complex Legislative offices
Congressional staff Government Accountability Office ( Comptroller General ) Architect of the Capitol Capitol Police ( Capitol Police Board ) Capitol Guide
Service ( Capitol Guide Board ) Congressional Budget Office ( CBO ) Compliance Library of Congress Government Publishing Office ( GPO ) Technology Assessment
Offices Senate Curator Historical Library House Congressional Ethics Emergency Planning , Preparedness , and Operations Interparliamentary Affairs Legislative
Counsel Law Revision Counsel Library Employees Senate Secretary Chaplain Curator Inspector General Historian Librarian Pages Parliamentarian Sergeant at Arms
and Doorkeeper House Chaplain Chief Administrative Officer Clerk Doorkeeper Floor Operations Floor Services Chief Historian Pages ( Page Board ) Parliamentarian
Postmaster Reading Clerk Sergeant at Arms Library of Congress Congressional Research Service ( reports ) Copyright Office ( Register of Copyrights ) Law Library
Poet Laureate THOMAS Adams Building Jefferson Building Madison Building Government Publishing Office Public Printer Congressional Pictorial Directory
Congressional Record Official Congressional Directory United States Government Manual Serial Set Statutes at Large United States Code Capitol Brumidi Corridors
Congressional Prayer Room Crypt Dome Statue of Freedom Rotunda Hall of Columns Statuary Hall Visitor Center The Apotheosis of Washington
</item 18>

<item 19>
List of United States federal legislation
( edit ) Acts of Congress are published in the United States Statutes at Large . Volumes 1 through 18 , which have all the statutes passed from 1789 to 1875 ,
are available on - line at the Library of Congress , here . In the list below , statutes are listed by X Stat . Y , where X is the volume of the Statutes at
Large and Y is the page number , as well as either the chapter or Public Law number . See examples below . Sessions ( Sess. . ) and Chapters ( ch. . ) ( edit )
Each Congress has two to four sessions . Under the numbering system used from 1789 until 1957 , the Acts in each session are numbered sequentially as Chapters .
This numbering included both laws applicable to the general public and laws relating to specific individuals , e.g. , to grant pensions to disabled veterans .
Public laws ( edit ) Since 1957 , Acts of Congress related to the general public have been designated in the form : Public Law X-Y where X is the number of the
ordinal Congress and Y is the number of the chronological order of the public Act in that Congress .
</item 19>

<item 20>
List of United States federal legislation
Template : US tax acts , and Category : United States federal taxation legislation Transportation : United States Department of Transportation # Related
legislation Veterans Affairs : United States Department of Veterans Affairs # Related legislation Water Resources , Navigation , Environmental Regulation :
United States Army Corps of Engineers # Public Laws affecting the Corps of Engineers ( partial ) Sources ( edit ) Acts listed by popular name , via Cornell
University Statutes at Large Volumes 1 through 18 , 1789 -- 1875 , via Library of Congress Volumes 19 through 64 , 1875 - 1950 , via Library of Congress Volumes
65 through 125 , 1951 - 2011 , via Government Publishing Office Public laws 93rd Congress through current Congress , via Congress.gov U.S. Code U.S. Code , via
Law Revision Counsel of the U.S. House of Representatives U.S. Code , via Cornell University U.S. Code , via the U.S. Government Publishing Office U.S. Code ,
via FindLaw.com Brian K. Landsberg ( ed ) , Major Acts of Congress .
</item 20>
=== END ITEM id=fe63b47dca3bf5f8 ===

=== ITEM id=aa49207da897ce22 ===
Gold sentences and facts:
Sentence 0: A regulatory site ( also known as an `` allosteric site '' ) is a site on an allosteric protein to which a modulator molecule ( or allosteric regulator ) binds . This ligand - binding site on a receptor or enzyme is distinct from the active site . Allosteric modulators alter enzyme activity by binding to the regulatory site . Some allosteric regulators activate enzymes , while others inhibit them . The working hypothesis is that when allosteric regulators bind to the regulatory site , the protein undergoes conformational changes which changes the enzyme 's activity .
  Fact 0.0: A regulatory site is also known as an allosteric site.
  Fact 0.1: A regulatory site is a site on an allosteric protein.
  Fact 0.2: A modulator molecule binds to a regulatory site on an allosteric protein.
  Fact 0.3: A modulator molecule is also known as an allosteric regulator.
  Fact 0.4: The ligand-binding site on a receptor or enzyme is distinct from the active site.
  Fact 0.5: Allosteric modulators alter enzyme activity by binding to the regulatory site.
  Fact 0.6: Some allosteric regulators activate enzymes.
  Fact 0.7: Other allosteric regulators inhibit enzymes.
  Fact 0.8: The working hypothesis is that when allosteric regulators bind to the regulatory site, the protein undergoes conformational changes.
  Fact 0.9: The working hypothesis is that these conformational changes change the enzyme's activity.

Retrieved items:
<item 1>
Regulatory site
Regulatory site - Wikipedia Regulatory site Jump to : navigation , search It has been suggested that this article be merged with Allosteric regulation . (
Discuss ) Proposed since October 2017 . This article does not cite any sources . Please help improve this article by adding citations to reliable sources .
Unsourced material may be challenged and removed . ( December 2009 ) ( Learn how and when to remove this template message ) A regulatory site ( also known as an
`` allosteric site '' ) is a site on an allosteric protein to which a modulator molecule ( or allosteric regulator ) binds . This ligand - binding site on a
receptor or enzyme is distinct from the active site . Allosteric modulators alter enzyme activity by binding to the regulatory site . Some allosteric regulators
activate enzymes , while others inhibit them . The working hypothesis is that when allosteric regulators bind to the regulatory site , the protein undergoes
conformational changes which changes the enzyme 's activity . This biochemistry article is a stub . You can help Wikipedia by expanding it .
</item 1>

<item 2>
Regulatory site
This biochemistry article is a stub . You can help Wikipedia by expanding it . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Regulatory_site&oldid=807494796 '' Categories : Protein structure Biochemistry stubs Hidden categories : Articles to
be merged from October 2017 All articles to be merged Articles lacking sources from December 2009 All articles lacking sources All stub articles Talk About
Wikipedia Add links This page was last edited on 28 October 2017 , at 09 : 38 . About Wikipedia
</item 2>

<item 3>
ATP synthase
The cryo - EM model of ATP synthase suggests that the peripheral stalk is a flexible structure that wraps around the complex as it joins F to F. Under the right
conditions , the enzyme reaction can also be carried out in reverse , with ATP hydrolysis driving proton pumping across the membrane . The binding change
mechanism involves the active site of a β subunit 's cycling between three states . In the `` loose '' state , ADP and phosphate enter the active site ; in the
adjacent diagram , this is shown in pink . The enzyme then undergoes a change in shape and forces these molecules together , with the active site in the
resulting `` tight '' state ( shown in red ) binding the newly produced ATP molecule with very high affinity . Finally , the active site cycles back to the open
state ( orange ) , releasing ATP and binding more ADP and phosphate , ready for the next cycle of ATP production . Physiological role ( edit ) Like other
enzymes , the activity of F F ATP synthase is reversible .
</item 3>

<item 4>
ATP synthase
5.5 - 6 : Polymerization motors Dynamin Tubulin Enzymes Activity Active site Binding site Catalytic triad Oxyanion hole Enzyme promiscuity Catalytically perfect
enzyme Coenzyme Cofactor Enzyme catalysis Regulation Allosteric regulation Cooperativity Enzyme inhibitor Classification EC number Enzyme superfamily Enzyme
family List of enzymes Kinetics Enzyme kinetics Eadie -- Hofstee diagram Hanes -- Woolf plot Lineweaver -- Burk plot Michaelis -- Menten kinetics Types EC1
Oxidoreductases ( list ) EC2 Transferases ( list ) EC3 Hydrolases ( list ) EC4 Lyases ( list ) EC5 Isomerases ( list ) EC6 Ligases ( list ) Molecular and
Cellular Biology portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=ATP_synthase&oldid=821081799 '' Categories : Enzymes Cellular respiration
Photosynthesis EC 3.6.
</item 4>

<item 5>
ATP synthase
ATP synthase - wikipedia ATP synthase Jump to : navigation , search ATP Synthase Molecular model of ATP synthase determined by X-ray crystallography . Stator is
not shown here . Identifiers EC number 3.6. 3.14 CAS number 9000 - 83 - 3 Databases IntEnz IntEnz view BRENDA BRENDA entry ExPASy NiceZyme view KEGG KEGG entry
MetaCyc metabolic pathway PRIAM profile PDB structures RCSB PDB PDBe PDBsum Gene Ontology AmiGO / QuickGO ( show ) Search PMC articles PubMed articles NCBI
proteins ATP synthase is an enzyme that creates the energy storage molecule adenosine triphosphate ( ATP ) . ATP is the most commonly used `` energy currency ''
of cells for most organisms . It is formed from adenosine diphosphate ( ADP ) and inorganic phosphate ( P ) .
</item 5>

<item 6>
ATP synthase
Simplified model of F F - ATPase alias ATP synthase of E. coli . Subunits of the enzyme are labeled accordingly . Rotation engine of ATP synthase . Located
within the thylakoid membrane and the inner mitochondrial membrane , ATP synthase consists of two regions F and F. F causes rotation of F and is made of c -
ring and subunits a , b , d , F6. F is made of α , β , γ , δ ( \ displaystyle \ alpha , \ beta , \ gamma , \ delta ) subunits . F has a water soluble par that
can hydrolyze ATP . F on the other hand has mainly hydrophobic regions . F F creates a pathway for protons movement across the membrane . F region ( edit ) The
F portion of ATP synthase is hydrophilic and responsible for hydrolyzing ATP . Subunits α ( \ displaystyle \ alpha ) and β ( \ displaystyle \ beta ) make a
hexamer with 6 binding sites . Three of them are catalytically inactive and they bind ADP . Other three subunits catalyze the ATP synthesis .
</item 6>

<item 7>
ATP synthase
`` Atomic model for the dimeric FO region of mitochondrial ATP synthase '' . Science . 358 ( 6365 ) : 936 -- 40 . doi : 10.1126 / science. aao4815 . PMID
29074581 . Jump up ^ Gresser MJ , Myers JA , Boyer PD ( October 1982 ) . `` Catalytic site cooperativity of beef heart mitochondrial F adenosine triphosphatase
. Correlations of initial velocity , bound intermediate , and oxygen exchange measurements with an alternating three - site model '' . The Journal of Biological
Chemistry . 257 ( 20 ) : 12030 -- 8 . PMID 6214554 . Jump up ^ Nakamoto RK , Baylis Scanlon JA , Al - Shawi MK ( August 2008 ) . `` The rotary mechanism of the
ATP synthase '' . Archives of Biochemistry and Biophysics. 476 ( 1 ) : 43 -- 50 . doi : 10.1016 / j. abb. 2008.05. 004 . PMC 2581510 .
</item 7>

<item 8>
ATP synthase
`` Partial resolution of the enzymes catalyzing oxidative phosphorylation. 8 . Properties of a factor conferring oligomycin sensitivity on mitochondrial
adenosine triphosphatase '' . The Journal of Biological Chemistry . 241 ( 10 ) : 2461 -- 6 . PMID 4223640 . Jump up ^ Mccarty RE ( November 1992 ) . `` A plant
biochemist 's view of H + - ATPases and ATP synthases `` . The Journal of Experimental Biology . 172 ( Pt 1 ) : 431 -- 441 . PMID 9874753 . Jump up ^ PDB : 5ARA
​ ; Zhou A , Rohou A , Schep DG , Bason JV , Montgomery MG , Walker JE , Grigorieff N , Rubinstein JL ( October 2015 ) . `` Structure and conformational states
of the bovine mitochondrial ATP synthase by cryo - EM '' . eLife. 4 : e10180 . doi : 10.7554 / eLife. 10180 . PMC 4718723 . PMID 26439008 .
</item 8>

<item 9>
ATP synthase
Jump up ^ Ahmad Z , Okafor F , Laughlin TF . `` Role of Charged Residues in the Catalytic Sites of Escherichia coli ATP Synthase '' . Journal of Amino Acids.
2011 : 785741 . doi : 10.4061 / 2011 / 785741 . PMID 22312470 . Jump up ^ Devenish RJ , Prescott M , Roucou X , Nagley P ( May 2000 ) . `` Insights into ATP
synthase assembly and function through the molecular genetic manipulation of subunits of the yeast mitochondrial enzyme complex '' . Biochimica et Biophysica
Acta. 1458 ( 2 -- 3 ) : 428 -- 42 . doi : 10.1016 / S0005 - 2728 ( 00 ) 00092 - X . PMID 10838056 . Jump up ^ Kabaleeswaran V , Puri N , Walker JE , Leslie AG ,
Mueller DM ( November 2006 ) . `` Novel features of the rotary catalytic mechanism revealed in the structure of yeast F ATPase '' .
</item 9>

<item 10>
ATP synthase
Proton and Sodium translocating F - type , V - type and A-type ATPases in OPM database The Nobel Prize in Chemistry 1997 to Paul D. Boyer and John E. Walker for
the enzymatic mechanism of synthesis of ATP ; and to Jens C. Skou , for discovery of an ion - transporting enzyme , Na + , K + - ATPase . Harvard Multimedia
Production Site -- Videos -- ATP synthesis animation David Goodsell : `` ATP Synthase - Molecule of the Month '' Membrane transport protein : ion pumps ,
ATPases / ATP synthase ( TC 3A2 - 3A3 ) F - , V - , and A-type ATPase ( 3. A.
</item 10>
=== END ITEM id=aa49207da897ce22 ===

=== ITEM id=13de7a23532dad47 ===
Gold sentences and facts:
Sentence 0:  He is mainly known for his spells at Real Sociedad where his offensive partnership with Nihat Kahveci was one of the best in Spain.
  Fact 0.0: He is mainly known for his spells at Real Sociedad.
  Fact 0.1: His offensive partnership with Nihat Kahveci at Real Sociedad was one of the best in Spain.
Sentence 1: Nihat Kahveci (born 23 November 1979) is a Turkish former footballer who played as a forward.
  Fact 1.0: Nihat Kahveci was born on 23 November 1979.
  Fact 1.1: Nihat Kahveci is a Turkish former footballer.
  Fact 1.2: Nihat Kahveci played as a forward.

Retrieved items:
<item 1>
C.D. Real Sociedad
Club Deportivo Real Sociedad, commonly known as Real Sociedad (] ), is a Honduran football club based on Tocoa, Colón, Honduras.
</item 1>

<item 2>
Darko Kovačević
Darko Kovačević (] ; Serbian Cyrillic: ; born 18 November 1973) is a Serbian former footballer who played as a forward.

 He began his career in Serbia with Proleter Zrenjanin and subsequently played for Red Star Belgrade, with whom he won a Yugoslav League title and two Yugoslav
Cups.

 His prolific performances earned him a move to Premier League side Sheffield Wednesday, although his time in England was less successful.

 He is mainly known for his spells at Real Sociedad where his offensive partnership with Nihat Kahveci was one of the best in Spain.

 Kovačević also had positive spells with Italian club Juventus and Greek side Olympiacos.

 At international level, he represented Yugoslavia at the 1998 FIFA World Cup and at UEFA Euro 2000.
</item 2>

<item 3>
Sport Mundi Tournament
The Sport Mundi Tournament is a Spanish pre-season women's football invitational charitable tournament held every August in Irun since 2005.

 It is contested by four teams, usually including regional powerhouses Athletic Bilbao and Real Sociedad.

 Athletic is the most successful team in the competition with four titles, followed by Levante UD and Real Sociedad with two each.
</item 3>

<item 4>
Admir Čavalić
Admir Čavalić is the Director of Association "Multi", a non-profit organization dedicated to promoting libertarian ideals in Bosnia and Herzegovina.

 "Multi" is the first non-profit organization registered in Bosnia and Herzegovina that advocates libertarian ideas.

 Čavalić is the director of OPEN Fest, biggest libertarian festival in Europe.

 Čavalić also works at Faculty of Economics University of Tuzla, as an assistant teacher.

 Čavalić with Dženan Smajić wrote "Islam and Free Market" in 2014.

 The book, that was published in Bosnian, provides arguments for Islam's connection with the ideas of economic liberalism.

 Čavalić made first bosnian documentary about economics, titled "Economy".
</item 4>

<item 5>
Katarina Ivanovska
Katarina Ivanovska (Macedonian: Катарина Ивановска ; born 18 August 1988) is a Macedonian model and actress.

 She began her modeling career in 2004, appearing at Milan Fashion Week after winning the Look Models International model search in Macedonia.

 In December, 2004, she appeared in a pictorial for "Elle" magazine and has also appeared in "Citizen K", "Stiletto" and the Italian and Russian "Vogue".

 She has been featured on the covers of "Diva" and "Maxima" magazines and in advertisements for D&G in 2006.

 She is considered the most successful Macedonian model.

 In 2010, Ivanovska appeared in Serbian "Elle" magazine.

 In 2011 she signed a contract for advertising Victoria's Secret products.

 In 2011 she got her first acting job in the Macedonian World War II film, "The Third Half", landing the lead role of a young Jewish girl named Rebecca.
</item 5>

<item 6>
Adnan Januzaj
Adnan Januzaj (] ; born 5 February 1995) is a Belgian professional footballer who plays as a winger for Spanish club Real Sociedad.

 Born and raised in Brussels, he began his career with Anderlecht before joining Manchester United in 2011 at the age of 16.

 Januzaj broke into the Manchester United first-team under manager David Moyes during the 2013–14 season, but struggled for opportunities under Moyes'
successors Louis van Gaal and José Mourinho, and had loan spells at Borussia Dortmund and Sunderland before joining Real Sociedad in July 2017.

 Januzaj made his full international debut in 2014 and later that year played for Belgium at the World Cup.
</item 6>

<item 7>
Jorge Lozano
In Davis Cup play, represented Mexico for 15 years, 1981–1995, won 12 doubles matches, and lost 12 as well.

 He lost 11 singles matches, and won 8, making his overall win / loss record at the Davis Cup 20–23.

 Lozano won his first title at Forest Hills in 1988, with his partner Todd Witsken, and won his last at Athens in 1993.

 He resides in Guadalajara, Mexico where he directs a tennis academy for kids and also coaches the men and women tennis team at the University Tec de Monterrey.

 He is currently the captain of the Mexican Davis Cup Team.
</item 7>

<item 8>
Dimitrije Đorđević (historian)
Đorđević was awarded his doctorate in 1962.

 In 1970, Đorđević took up a position as a Full Professor of History at the University of California, Santa Barbara, joining a strong faculty in European
History including Joachim Remak, Leonard Marsak, and C. Warren Hollister.

 He was elected a member of the Serbian Academy of Science and Arts in 1985.

 A popular undergraduate lecturer and graduate mentor at the University of California, Santa Barbara, in 1992 many of his former students contributed to his
"Festschrift" entitled "Scholar, Patriot, Mentor: Historical Essays in Honor of Dimitrije Djordjevic".

 In retirement, Đorđević published his autobiography, "Scars and Memory: Four Lives in One Lifetime", describing his World War II and post World War II
experiences.

 Professor Đorđević died in Santa Barbara on March 5, 2009.
</item 8>

<item 9>
Real Sociedad Femenino
Real Sociedad Femenino is the women's football section of Real Sociedad de Fútbol.

 Founded in 2004
</item 9>

<item 10>
Lippo Hertzka
Lippo Hertzka (19 November 1904 – 14 March 1951) was a Hungarian football player and manager.

 He played for Essener Turnerbund, MTK Budapest and Real Sociedad.

 After retiring, he coached seven teams, including Real Sociedad and Real Madrid, a team which he coached for 2 years (1930–1932) and led to an undefeated La
Liga championship during the 1931-32 season, which meant the first La Liga title for the "white" squad.

 He also won two league titles in Portugal for Benfica.
</item 10>

<item 11>
Gerasim Zelić
Gerasim Zelić (Serbian: Герасим Зелић ; 1752–1828) was a renowned Serbian Orthodox Church archimandrite, traveller and writer (a contemporary and compatriot of
Dositej Obradović).

 His chief work is "Žitije" (Lives), in three volumes.

 They are memoirs of his travels throughout western Europe, Russia and Asia Minor from the latter half of the 18th century to the first decade of the 19th
century and the famous personalities (Napoleon, Prince Eugène, Viceroy of Naples, Joseph II, Holy Roman Emperor, Leopold II, Holy Roman Emperor, Francis II,
Holy Roman Emperor, Semyon Zorich, Catherine the Great, Alexander I of Russia, Stanisław August Poniatowski, Dositej Obradović) he met.

 He had valuable original notes on people, religions, manners, customs, trade, etc.
</item 11>

<item 12>
2013–14 Real Sociedad season
The 2013–14 season was Real Sociedad's 67th season in La Liga.

 Real Sociedad finished 7th in the league and reached the semifinals of the Copa del Rey.

 The Basque failed to make it out of the group stages of the UEFA Champions League.
</item 12>

<item 13>
2015 Macedonian Football Supercup
The 2015 Macedonian Supercup was the 3rd Macedonian Football Supercup, an annual Macedonian football match played between the winners of the previous season's
First League and Macedonian Cup.

 The game will be played between Rabotnički, who beat Teteks to win the 2015 Macedonian Cup Final, and Vardar, champions of the 2014–15 First League.

 It was played at Philip II Arena, Skopje and was won by Vardar by 4–3 on penalties after the match was ended 1–1 after the regular and extra time.
</item 13>

<item 14>
José Antonio Santamaría Mikel Vaqueriza
José Antonio Santamaría Mikel Vaqueriza (born 16 March 1946 in San Sebastián, Guipúzcoa, Spain; died 19 January 1993) was a Spanish footballer.

 During his career as a professional footballer, Santamaría played for SD Eibar (1963 to 1964), Real Sociedad (1964 to 1967), Real Sociedad (1967 to 1971),
Hercules CF (1971 to 1974) finishing his career at CE Sabadell FC (1974 to 1975).

 After retiring from football he had a career as an entrepreneur in the hospitality sector.

 He was killed in an attack committed by ETA in 1993.
</item 14>

<item 15>
Ivan Mustapić
Ivan Mustapić (born 9 July 1966 in Posušje, SR Bosnia and Herzegovina, SFR Yugoslavia) is a former Croatian javelin thrower.

 He competed for Croatia at the 1992 Summer Olympics.

 He was also Croatian national javelin throw champion four times.

 His personal best throw was 82.70 metres, achieved in 1992.

 He competed at the World Championships in Athletics on three occasions, having his best finish (20th) in 1993.
</item 15>

<item 16>
Nihat Kahveci
Nihat Kahveci (born 23 November 1979) is a Turkish former footballer who played as a forward.
</item 16>

<item 17>
Dimitrije Đorđević (historian)
Dimitrije "Mita" Đorđević (Serbian: Димитрије Ђорђевић ; 27 February 1922 – 5 March 2009) was a widely published historian of Modern European history,
especially of the Balkans.

 Đorđević was born in Belgrade to a prominent Serbian family.

 When he was a law student, the Germans invaded Yugoslavia during World War II and he joined the resistance movement of Dragoljub Mihailovic.

 Đorđević was captured by the Germans and was imprisoned, ultimately in Mauthausen-Gusen concentration camp in Austria.

 He survived the war, but was in turn imprisoned by the communist regime in post World War II Yugoslavia.

 After he was pardoned and released, Đorđević was eventually allowed to commence study at the University of Belgrade, where he was a student of Vaso Čubrilović
(one of the members of the Young Bosnia who conspired to assassinate Franz Ferdinand which led to the outbreak of World War I).
</item 17>

<item 18>
2014 Rogers Cup – Women's Doubles
Jelena Janković and Katarina Srebotnik were the defending champions, but they chose not to compete together.

 Janković played alongside Klára Koukalová, but lost in the second round to Michaëlla Krajicek and Barbora Záhlavová-Strýcová.

 Srebotnik teamed up with Květa Peschke, but lost in the second round to Chan Hao-ching and Chan Yung-jan.

<br>
</item 18>

<item 19>
Ivan Toplak
Ivan Toplak (Serbian Cyrillic: Ивaн Toплaк; born September 21, 1931 in Belgrade) is a former Yugoslavian football player and manager.

 He earned 1 cap for Yugoslavia.

 He started his career at Branik in Maribor, where his family moved in 1943 from Belgrade.
</item 19>

<item 20>
Real Sociedad
Real Sociedad de Fútbol, S.A.D., more commonly referred to as Real Sociedad (] ; "Royal Society") or La Real, is a Spanish football club based in the city of
San Sebastián, Basque Country, founded on 7 September 1909.

 It plays its home matches at the 32,000-capacity Anoeta Stadium.

 Real Sociedad won the Liga title in 1980–81 and 1981–82, and last finished runners-up in 2002–03.

 The club has also won the Copa del Rey twice, in 1909 and 1987.

 It contests the Basque derby against rivals Athletic Bilbao.

 Real Sociedad were founder members of La Liga in 1928, and its longest spell in the top flight was for 40 seasons, from 1967 to 2007.
</item 20>
=== END ITEM id=13de7a23532dad47 ===
