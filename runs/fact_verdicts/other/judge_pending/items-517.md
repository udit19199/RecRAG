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

=== ITEM id=893ddfc79e2661dc ===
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
List of United States federal legislation
MacMillan Reference Books ( December 2003 ) ISBN 0 - 02 - 865749 - 7 References ( edit ) Jump up ^ See , e.g. , Act of Aug. 11 , 1790 , ch. 44 , 6 Stat. 3 Jump
up ^ About Bills , Resolutions , and Laws United States Congress House of Representatives Senate ( 114th ← 115th → 116th ) Lists of congressional lists Members
and leaders Members Current By length of service Freshmen Youngest members Resident Commissioner of Puerto Rico Delegates Senate Current by seniority Dean of
the Senate Former U.S. Senators living Earliest serving Earliest living Expelled or censured Classes Born outside the U.S. House Current by seniority Dean of
the House Former U.S. Representatives living Oldest living Earliest serving Expelled , censured ,
</item 1>

<item 2>
State legislature (United States)
If the majority vote in favor of the bill , it is recorded as passed . Transmission to second house ( edit ) A bill that is passed in one house is transmitted ,
along with a formal message , to the other house . If the bill is not reported from committee or is not considered by the full house , the bill is defeated .
The house of origin , upon return of its amended bill , may take any one of several courses of action . It may concur in the amendment by the adoption of a
motion to that effect ; then the bill , having been passed by both houses in identical form , is ready for enrollment . Another possibility is that the house of
origin may adopt a motion to non-concur in the amendment , at which point the bill dies . Finally , the house of origin may refuse to accept the amendment but
request that a conference committee be appointed . The other house usually agrees to the request , and the presiding officer of each house appoints members to
the conference committee .
</item 2>

<item 3>
State legislature (United States)
Duties and influence ( edit ) The Iowa State Capitol building , where the Iowa General Assembly convenes As a legislative branch of government , a legislature
generally performs state duties for a state in the same way that the United States Congress performs national duties at the national level . Generally , the
same system of checks and balances that exists at the Federal level also exists between the state legislature , the state executive officer ( governor ) and the
state judiciary , though the degree to which this is so varies from one state to the next . During a legislative session , the legislature considers matters
introduced by its members or submitted by the governor . Businesses and other special interest organizations often lobby the legislature to obtain beneficial
legislation , defeat unfavorably perceived measures , or influence other legislative action . A legislature also approves the state 's operating and capital
budgets , which may begin as a legislative proposal or a submission by the governor . Under the terms of Article V of the U.S. Constitution , state lawmakers
retain the power to ratify Constitutional amendments which have been proposed by the Congress and they also retain the ability to call for a national convention
to directly pass amendments to the U.S. Constitution .
</item 3>

<item 4>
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
</item 4>

<item 5>
List of United States federal legislation
However , most executive branch and Judicial Branch regulations must originate in a congressional grant of power . See also : Executive orders of the President
; regulations of Executive branch departments and administrative agencies ; and the procedural rules of the federal courts . Contents ( hide ) 1 Publication of
the law 1.1 Statutes at Large ( Stat . ) 1.2 Sessions ( Sess . ) and Chapters ( ch . ) 1.3 Public laws 1.4 Examples 2 Congress of the Confederation 3 United
States Congress 3.1 1789 to 1901 : 1st through 56th Congresses 3.2 1901 to 2001 : 57th through 106th Congresses 3.3 2001 to present : 107th and subsequent
Congresses 4 See also 5 Sources 6 References Publication of the law ( edit ) Statutes at Large ( Stat. . ) ( edit ) Acts of Congress are published in the United
States Statutes at Large .
</item 5>

<item 6>
List of United States federal legislation
Representatives living Oldest living Earliest serving Expelled , censured , and reprimanded Leaders Senate President ( list ) President pro tempore ( list )
Majority and minority leaders Assistant party leaders Democratic Caucus ( Chair Secretary Policy Committee Chair ) Republican Conference ( Chair Vice-Chair
Policy Committee Chair ) House Speaker Leaders Bipartisan Legal Advisory Group Democratic Caucus Republican Conference Districts List Apportionment Caucuses ,
women and minorities Congressional caucus African Americans in the House Congressional Black Caucus African Americans in the Senate Arab and Middle - Eastern
members Asian Pacific American members Congressional Asian Pacific American Caucus Hispanic and Latino members Congressional Hispanic Caucus Congressional
Hispanic Conference Jewish members LGBT members LGBT Equality Caucus Native American members Women in the House Congressional Caucus for Women 's Issues Women
in the Senate Related By length of service historically Powers , privileges , procedure , committees , history , and media Powers Article I Copyright Commerce (
Dormant ) Contempt of Congress Declaration of war Impeachment Naturalization `` Necessary and Proper '' Power of enforcement Taxing / spending Privileges and
benefits Salaries Franking Immunity Procedure Act of Congress ( list ) Appropriation bill Blue slip Budget resolution Censure Closed sessions House Senate
Cloture Concurrent resolution Continuing resolution Dear colleague letter Discharge petition Engrossed bill
</item 6>

<item 7>
State legislature (United States)
The bills that reach the Governor less than a specified number of days before the end of the session may be approved by him or her within ten days after
adjournment . The bills not approved within that time do not become law . This is known as a `` pocket veto '' . This is the most conclusive form of veto , for
the Legislature ( having adjourned ) has no chance to reconsider the vetoed measure . Constitutional amendments ( edit ) Sometimes what the legislature wishes
to accomplish can not be done simply by the passage of a bill , but rather requires amending the state constitution . Each state has specified steps intended to
make it difficult to alter the constitution without the sufficient support of either the legislature , or the people , or both . Aspects of the career of the
state legislator ( edit ) In most states , a new state legislature convenes in January of the odd - numbered year after the election of members to the larger
chamber . The period during which the legislature remains in session varies .
</item 7>

<item 8>
State legislature (United States)
This article is part of a series on the Politics of the United States of America Federal Government ( show ) Constitution of the United States Law Taxation
Legislature ( show ) United States Congress House of Representatives Speaker Paul Ryan ( R ) Majority Leader Kevin McCarthy ( R ) Minority Leader Nancy Pelosi (
D ) Congressional districts United States Senate President Mike Pence ( R ) President Pro Tempore Orrin Hatch ( R ) President Pro Tempore Emeritus Patrick Leahy
( D ) Majority Leader Mitch McConnell ( R ) Minority Leader Chuck Schumer ( D ) Executive ( show ) President of the United States Donald Trump ( R ) Vice
President of the United States Mike Pence ( R ) Cabinet Federal agencies Executive Office Judiciary ( show ) Supreme Court of the United States Chief Justice
John Roberts Kennedy Thomas Ginsburg Breyer Alito Sotomayor Kagan Gorsuch Courts of Appeals District Courts ( list ) Other tribunals Elections ( show )
Presidential elections Midterm elections Off - year elections Political parties ( show ) Democratic Republican Third parties Federalism ( show ) State
Government Governors Legislatures ( List ) State courts Local government Other countries Atlas A state legislature in the United States is the legislative body
of any of the 50 U.S. states .
</item 8>

<item 9>
State legislature (United States)
Upon introduction , a bill is usually read by its title only , constituting the first reading of the bill . Because a bill is usually read by title only , it is
important that the title give the members notice of the subject matter contained in the bill . Committees ( edit ) General information ( edit ) As with other
legislative bodies throughout the world , U.S. state legislatures operate mainly through committees when considering proposed bills . Thus , committee action is
probably the most important phase of the legislative process . Most bills can not be enacted into law until it has been referred to , acted upon by , and
returned from , a standing committee in each house . Reference to committee usually follows the first reading of the bill . Each committee is set up to consider
bills relating to a particular subject . Standing committees are charged with the important responsibility of examining bills and recommending action to the
Senate or House . Often on days when a legislature is not in session , the committees of each house meet and consider the bills that have been referred to them
to decide if the assigned bills should be reported for further action .
</item 9>

<item 10>
List of United States federal legislation
( edit ) Acts of Congress are published in the United States Statutes at Large . Volumes 1 through 18 , which have all the statutes passed from 1789 to 1875 ,
are available on - line at the Library of Congress , here . In the list below , statutes are listed by X Stat . Y , where X is the volume of the Statutes at
Large and Y is the page number , as well as either the chapter or Public Law number . See examples below . Sessions ( Sess. . ) and Chapters ( ch. . ) ( edit )
Each Congress has two to four sessions . Under the numbering system used from 1789 until 1957 , the Acts in each session are numbered sequentially as Chapters .
This numbering included both laws applicable to the general public and laws relating to specific individuals , e.g. , to grant pensions to disabled veterans .
Public laws ( edit ) Since 1957 , Acts of Congress related to the general public have been designated in the form : Public Law X-Y where X is the number of the
ordinal Congress and Y is the number of the chronological order of the public Act in that Congress .
</item 10>

<item 11>
State legislature (United States)
Conference committees ( edit ) A conference committee is often empaneled to discuss the points of difference between the two houses ' versions of the same bill
, and tries to reach an agreement between them so that the identical bill can be passed by both houses . If an agreement is reached and if both houses adopt the
conference committee 's report , the bill is passed . If either house refuses to adopt the report of the conference committee , a motion may be made for further
conference . If a conference committee is unable to reach an agreement , it may be discharged , and a new conference committee may be appointed . Some highly
controversial bills may be referred to several different conference committees . If an agreement is never reached in conference prior to the end of the
legislative session , the bill is lost . When a bill has passed both houses in identical form , it is then ready for transmittal to the Governor . Presentation
to the governor ( edit ) Once a bill reaches the governor , he or she may sign it , which completes its enactment into law . From this point , the bill becomes
an act , and remains the law of the state unless repealed by legislative action , or overturned by a court decision .
</item 11>

<item 12>
List of United States federal legislation
This numbering is continuous across sessions of Congress and does not include acts relating to individuals , which are analogously given Private Law X-Y
designations . ( From 1901 to 1957 , the Statutes at Large listed both a chapter and a Public / Private number for each act ) See examples below. There are many
laws . Examples ( edit ) The Militia Act of 1862 of July 17 , 1862 , Sess. 2 , ch. 201 , was the 201st Act of the second session of the 37th Congress . The
National Banking Act of February 25 , 1863 , Sess. 3 , ch. 58 , was the 58th Act of the third session of the 37th Congress . The Global Anti-Semitism Review Act
of 2004 of October 16 , 2004 , Pub. L. 108 -- 332 , 118 Stat. 1282 , was the 332nd Act of Congress ( statute ) passed in the 108th Congress . It can be found in
volume 118 of the U.S. Statutes at Large , starting at page 1282 .
</item 12>

<item 13>
List of United States federal legislation
Template : US tax acts , and Category : United States federal taxation legislation Transportation : United States Department of Transportation # Related
legislation Veterans Affairs : United States Department of Veterans Affairs # Related legislation Water Resources , Navigation , Environmental Regulation :
United States Army Corps of Engineers # Public Laws affecting the Corps of Engineers ( partial ) Sources ( edit ) Acts listed by popular name , via Cornell
University Statutes at Large Volumes 1 through 18 , 1789 -- 1875 , via Library of Congress Volumes 19 through 64 , 1875 - 1950 , via Library of Congress Volumes
65 through 125 , 1951 - 2011 , via Government Publishing Office Public laws 93rd Congress through current Congress , via Congress.gov U.S. Code U.S. Code , via
Law Revision Counsel of the U.S. House of Representatives U.S. Code , via Cornell University U.S. Code , via the U.S. Government Publishing Office U.S. Code ,
via FindLaw.com Brian K. Landsberg ( ed ) , Major Acts of Congress .
</item 13>

<item 14>
President of the United States
Take no action on the legislation within the above timeframe -- the bill becomes law , as if the president had signed it , unless Congress is adjourned at the
time , in which case it does not become law ( a pocket veto ) . In 1996 , Congress attempted to enhance the president 's veto power with the Line Item Veto Act
. The legislation empowered the president to sign any spending bill into law while simultaneously striking certain spending items within the bill , particularly
any new spending , any amount of discretionary spending , or any new limited tax benefit . Congress could then repass that particular item . If the president
then vetoed the new legislation , Congress could override the veto by its ordinary means , a two - thirds vote in both houses . In Clinton v. City of New York ,
524 U.S. 417 ( 1998 ) , the U.S. Supreme Court ruled such a legislative alteration of the veto power to be unconstitutional .
</item 14>

<item 15>
List of United States federal legislation
Statutes at Large , starting at page 1282 . The Help America Vote Act of October 29 , 2002 , Pub. L. 107 -- 252 , 116 Stat. 1666 , was the 252nd Act of the
107th Congress . It can be found in volume 116 of the U.S. Statutes at Large , starting at page 1666 . Congress of the Confederation ( edit ) Main article :
Congress of the Confederation September 22 , 1783 : Confederation Congress Proclamation of 1783 April 23 , 1784 : Land Ordinance of 1784 May 21 , 1785 : Land
Ordinance of 1785 July 13 , 1787 : Ordinance of 1787 : The Northwest Territorial Government ( `` Northwest Ordinance '' ) United States Congress ( edit ) 1789
to 1901 : 1st through 56th Congresses ( edit ) Main article : List of United States federal legislation ,
</item 15>

<item 16>
List of United States federal legislation
List of United States federal legislation - wikipedia List of United States federal legislation Jump to : navigation , search This article includes a list of
references , but its sources remain unclear because it has insufficient inline citations . Please help to improve this article by introducing more precise
citations. ( April 2016 ) ( Learn how and when to remove this template message ) See also : Category : United States federal legislation This is a chronological
, but still incomplete , list of United States federal legislation . Congress has enacted approximately 200 -- 600 statutes during each of its 115 biennial
terms , so that more than 20,000 statutes have been enacted since 1789 . At the federal level in the United States , legislation ( i.e. , `` statutes '' or ``
statutory law '' ) consists exclusively of Acts passed by the Congress of the United States and its predecessor , the Continental Congress , that were either
signed into law by the President or passed by Congress after a presidential veto . Legislation is not the only source of regulations with the force of law .
However , most executive branch and Judicial Branch regulations must originate in a congressional grant of power .
</item 16>

<item 17>
State legislature (United States)
If the governor does not approve of the bill , he or she may veto it . In the event of a veto , the governor returns the bill to the house in which it
originated , with a message explaining his or her objections and suggesting any amendments ( if applicable ) which might remove those objections . The bill is
then reconsidered , and if a simple majority of the members of both houses agrees to the proposed executive amendments , it is returned to the Governor , as he
or she revised it , for his or her signature . On the other hand , a simple majority of the members of each house can choose to approve a vetoed bill precisely
as the Legislature originally passed it , in which case it becomes a law over the governor 's veto . This is in contrast to the practice in most states and the
federal government , which require a two - thirds majority in both houses to override a governor 's veto . If the Governor fails to return a bill to the
legislative house in which it originated within a specified number of days after it was presented to him or her , it becomes a law without their signature .
</item 17>

<item 18>
President of the United States
Critics of the privilege claim its use has become a tool for the government to cover up illegal or embarrassing government actions . Legislative facilitator The
Constitution 's Ineligibility Clause prevents the president ( and all other executive officers ) from simultaneously being a member of Congress . Therefore ,
the president can not directly introduce legislative proposals for consideration in Congress . However , the president can take an indirect role in shaping
legislation , especially if the president 's political party has a majority in one or both houses of Congress . For example , the president or other officials
of the executive branch may draft legislation and then ask senators or representatives to introduce these drafts into Congress . The president can further
influence the legislative branch through constitutionally or statutorily mandated , periodic reports to Congress . These reports may be either written or oral ,
but today the greatest in importance are given as the oral State of the Union addresses , which often outline the president 's legislative proposals for the
coming year . Additionally , the president may attempt to have Congress alter proposed legislation by threatening to veto that legislation unless requested
changes are made .
</item 18>

<item 19>
State legislature (United States)
Post-committee ( edit ) Reports of committee ( edit ) After a committee has completed work on a bill , it reports the bill to the appropriate house during the
`` reports of committees '' in the daily order of business . Reported bills are immediately given a second reading . The houses do not vote on a bill at the
time it is reported ; however , reported bills are placed on the calendar for the next legislative day . This second reading is made by title only . The regular
calendar is a list of bills that have been favorably reported from committee and are ready for consideration by the membership of the entire house . Third
reading ( edit ) Regardless of how a bill is placed on the calendar , once the bill is considered and adopted , this is called the third reading . It is at this
third reading of the bill that the entire legislature gives consideration to its passage . At this time , the bill may be studied in detail , debated , amended
, and read at length before final passage . If the majority vote in favor of the bill , it is recorded as passed .
</item 19>

<item 20>
State legislature (United States)
For most bills , the recommendations of the committee are followed , although either house is free to accept or reject the action of the committee . Bills
reported favorably by a committee may be placed on a regular calendar ( the agenda of the deliberative body ) . Most of the work of the legislature is done by
committees . The legislature as a whole relies on its committees to report out only those bills deserving the consideration of the entire house . Through
standing committees , each bill is addressed by a group of members who have special knowledge of its subject . Some members of the legislature have expert
knowledge of particular subjects of legislation , and these members are usually placed on committees to take full advantage of this specialized knowledge . For
this reason , the legislature often accepts the final recommendations of its standing committees . As has been noted , however , the legislature does not
completely abdicate its responsibility for the consideration of pending bills . If the need arises , the members of either house can force a committee to take
action on a bill , or they can ignore the committee 's recommendations .
</item 20>
=== END ITEM id=893ddfc79e2661dc ===

=== ITEM id=b050ee28c716b550 ===
Gold sentences and facts:
Sentence 0: `` The Gift of the Magi '' is a short story , written by O. Henry ( a pen name for William Sydney Porter ) , about a young husband and wife and how they deal with the challenge of buying secret Christmas gifts for each other with very little money . As a sentimental story with a moral lesson about gift - giving , it has been a popular one for adaptation , especially for presentation at Christmas time . The plot and its twist ending are well - known , and the ending is generally considered an example of comic irony . It was allegedly written at Pete 's Tavern on Irving Place in New York City .
  Fact 0.0: The Gift of the Magi is a short story.
  Fact 0.1: The Gift of the Magi was written by O. Henry.
  Fact 0.2: O. Henry is a pen name for William Sydney Porter.
  Fact 0.3: The Gift of the Magi is about a young husband and wife.
  Fact 0.4: The husband and wife deal with the challenge of buying secret Christmas gifts for each other with very little money.
  Fact 0.5: The Gift of the Magi is a sentimental story with a moral lesson about gift-giving.
  Fact 0.6: The Gift of the Magi has been a popular story for adaptation.
  Fact 0.7: The Gift of the Magi has been especially popular for presentation at Christmas time.
  Fact 0.8: The plot of The Gift of the Magi is well-known.
  Fact 0.9: The twist ending of The Gift of the Magi is well-known.
  Fact 0.10: The ending of The Gift of the Magi is generally considered an example of comic irony.
  Fact 0.11: The Gift of the Magi was allegedly written at Pete's Tavern on Irving Place in New York City.

Retrieved items:
<item 1>
Go Tell It on the Mountain (song)
Yule Cat Yule Lads Zwarte Piet Gift - bringers Saint Nicholas Santa Claus List of Christmas gift - bringers by country Traditions Advent calendar Advent candle
Advent wreath Boar 's Head Feast Candle arches Cards Carols by Candlelight Cavalcade of Magi Crackers Decorations Events and celebrations Feast of the Seven
Fishes Flying Santa Google Santa Tracker Hampers Las Posadas Letters Lights Markets Meals and feasts Moravian star Nine Lessons and Carols NORAD Tracks Santa
Nutcrackers dolls Ornaments Parades list Piñatas Pyramids Räuchermann Seals Secret Santa Spanbaum Stamps Stockings Tree Twelve Days Wassailing Windows Yule Goat
Yule log By country Australia and New Zealand Denmark Germany Hawaii Hungary Iceland Indonesia Ireland Mexico Norway Philippines Poland Romania Russia Scotland
Serbia Sweden Ukraine Music Carols list Hit singles UK Hit singles US Music books Carols for Choirs The Oxford Book of Carols The New Oxford Book of Carols Piae
Cantiones Other media Films Poetry `` Old Santeclaus with Much Delight '' `` A Visit from St. Nicholas '' Television specials Yule Log In modern society Advent
Conspiracy Black Friday ( partying ) Black Friday ( shopping ) Bronner
</item 1>

<item 2>
O. Henry’s short story “The Gift of the Magi,” first published in 1905 and collected in *The Four Million* (1906), follows impoverished newlyweds Della and Jim.
Della sells her hair to buy Jim a watch chain; Jim sells his watch to buy her combs. Their gifts are now unusable, but their mutual sacrifices reveal the depth
of their love. The twist-ending irony echoes the Biblical Magi and underscores love’s value over possessions. The
</item 2>

<item 3>
The Gift of the Magi
It was allegedly written at Pete 's Tavern on Irving Place in New York City . The story was initially published in The New York Sunday World under the title ``
Gifts of the Magi '' on December 10 , 1905 . It was first published in book form in the O. Henry Anthology The Four Million in April 1906 . Contents ( hide ) 1
Summary 2 Adaptations 3 References 4 External links Summary ( edit ) Mr. James Dillingham Young ( `` Jim '' ) and his wife , Della , are a couple living in a
modest apartment . On Christmas Eve , with only $1.87 in hand , and desperate to find a gift for Jim , Della sells her hair for $20 to a nearby hairdresser
named Madame Sofronie , and eventually finds a platinum pocket watch fob chain for Jim 's watch for $21 . Satisfied with the perfect gift for Jim , Della runs
home and begins to prepare pork chops for dinner . At 7 o'clock , Della sits at a table near the door , waiting for Jim to come home .
</item 3>

<item 4>
The Gift of the Magi
In 1992 , in Rugrats episode 27 `` The Santa Experience '' , Phil does n't know what to get Lil , so Angelica convinces him to give up his precious Reptar to
get Lil markers for her Color Me book , and then convinces Lil to give up the Color Me book to get a space helmet for Phil 's Reptar even though Angelica was
now in possession of it . The twins both believe the sacrifice is the greatest gift of all , leaving Angelica in bitter Christmas spirits until she returns the
original gifts . The Squirrel Nut Zippers song `` Gift of the Magi '' from their 1998 album Christmas Caravan is a duet sung from the point of view of both Jim
and Della . Emmet Otter 's Jug - Band Christmas , which is a twist on `` The Gift of the Magi '' , is a children 's storybook by Russell Hoban which was first
published in 1971 . In 1977 , Muppet creator Jim Henson produced a one - hour television adaptation of the story , filmed in Toronto for HBO in the United
States and CBC in Canada .
</item 4>

<item 5>
A broad index of Christmas-related subjects, covering Christian traditions and the Nativity story (Advent, Jesus, Mary, Joseph, the Magi, shepherds, Epiphany,
and related events); seasonal celebrations and customs (Christmas Eve, Boxing Day, cards, calendars, candles, and gift-giving); and folklore, including Saint
Nicholas, Santa Claus, regional gift-bringers, elves, Krampus, and other winter figures. Also listed are Christmas songs and traditions such as Yule
</item 5>

<item 6>
The Gift of the Magi
The Gift of the Magi - wikipedia The Gift of the Magi Jump to : navigation , search This article is about the short story . For the Magi that visited baby Jesus
, see Biblical Magi . For other uses , see The Gift of the Magi ( disambiguation ) . `` The Gift of the Magi '' Author O. Henry Country United states Language
English Genre ( s ) Short story Published in The Four Million Publication type Anthology Publication date December 10 , 1905 ( newspaper ) ; April 10 , 1906 (
book ) `` The Gift of the Magi '' is a short story , written by O. Henry ( a pen name for William Sydney Porter ) , about a young husband and wife and how they
deal with the challenge of buying secret Christmas gifts for each other with very little money . As a sentimental story with a moral lesson about gift - giving
, it has been a popular one for adaptation , especially for presentation at Christmas time . The plot and its twist ending are well - known , and the ending is
generally considered an example of comic irony . It was allegedly written at Pete 's Tavern on Irving Place in New York City .
</item 6>

<item 7>
The Gift of the Magi
LiteraryTraveler.com . Jump up ^ Не буду гангстером , дорогая Jump up ^ Mickey 's Once Upon A Christmas on IMDb Jump up ^ O. Henry on IMDb Jump up ^ Raincoat on
IMDb Jump up ^ The Gift of the Magi ( 2014 ) - IMDb Jump up ^ Darovete Na Vlahvite ( 2013 ) - IMDb Jump up ^ St. Germain , Mark ; Courts , Randy ( 1984 ) . The
Gifts of the Magi . New York : Dramatists Play Service , Inc . ISBN 978 - 0 - 8222 - 1461 - 8 Jump up ^ Watch A Trump Christmas from Saturday Night Live on
NBC.com , retrieved 2017 - 08 - 03 External links ( edit ) Wikisource has original text related to this article : The Gift of the Magi `` The Gift of the Magi
'' by O.
</item 7>

<item 8>
The Gift of the Magi
The special premiered on HBO on December 17 , 1978 . The special later aired on ABC in 1980 and on Nickelodeon in the 1990s . The special features several
original songs written by songwriter Paul Williams . The sketch comedy show Studio C contains a skit called `` Gift of the Magi '' in which Jim and Della argue
over their gift - giving . The television series My Little Pony : Friendship is Magic has the episode `` The Gift of the Maud Pie '' in which Pinkie Pie gives
Maud a perfect gift , costing her the confetti - using Party Cannon . Maud 's gift in return was confetti for the cannon of which Pinkie Pie had sold . Radio
drama series Adventures in Odyssey features a comedic adaptation of this story in its episode `` Gifts for Madge & Guy '' The animated sketch comedy series
Robot Chicken features a parody of the story in its fourth season , except that Jim does not sell his watch and instead buys Della lingerie , much to her
consternation . Joni Mitchell wrote and performed , but never recorded , a song based on the story .
</item 8>

<item 9>
The Gift of the Magi
Adaptations ( edit ) The story has been adapted to films , The Sacrifice ( 1909 ) , Love 's Surprises Are Futile ( 1916 ) , The Gift of the Magi ( 1917 ) , a
segment of O. Henry 's Full House ( 1952 ) , The Gift of Love ( 1978 ) , The Gift of the Magi ( 1958 ) , Dary magów ( Poland , 1972 ) , Christmas Eve on Sesame
Street ( 1978 ) , I 'll not be a gangster , love ( Не буду гангстером , дорогая / Nebūsiu gangsteriu , brangioji , USSR , 1978 ) , Mickey 's Once Upon a
Christmas ( 1999 ) , The Gift of the Magi ( 2004 ) and the short film for the Irish band The Script in 2010 called For the First Time . Love , another French
movie , based some of its scenes on this story . Raincoat ( 2004 ) , a Hindi film directed by Rituparno Ghosh is an adaptation of the story .
</item 9>

<item 10>
The Gift of the Magi
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 10>

<item 11>
The Gift of the Magi
Unusually late , Jim walks in and immediately stops short at the sight of Della , who had previously prayed that she was still pretty to Jim . Della then admits
to Jim that she sold her hair to buy him his present . Jim gives Della her present -- an assortment of combs , useless now that her hair is short . Della then
shows Jim the chain she bought for him , to which Jim says he sold his watch to get the money to buy her combs . Although Jim and Della are now left with gifts
that neither one can use , they realize how far they are willing to go to show their love for each other , and how priceless their love really is . The story
ends with the narrator comparing the pair 's mutually sacrificial gifts of love with those of the Biblical Magi .
</item 11>

<item 12>
The Gift of the Magi
Joni Mitchell wrote and performed , but never recorded , a song based on the story . The opening sketch of the December 10 , 1988 episode of Season 14 of
Saturday Night Live reimagines `` The Gift of the Magi '' as Donald and Ivana Trump ( played by Phil Hartman and Jan Hooks ) selling their yacht Princess and
estate Mar - a-Lago , each in order to pay for a gift intended to adorn the other . References ( edit ) Jump up ^ `` The Gift of the Magi is published -- This
Day in History -- 4 / 10 / 1906 '' . history.com. 2011 . Retrieved November 16 , 2011 . Jump up ^ `` O'Henry and The Gift of the Magi '' . LiteraryTraveler.com
.
</item 12>

<item 13>
Santa Claus embodies both cherished ideals—childhood innocence, generosity, love, justice, and mercy—and modern problems such as materialism, corporate greed,
and media influence. Unlike Saint Nicholas, who gave to the needy, today’s Santa is associated with conspicuous consumption. In the Czech Republic, some
advertising professionals oppose the imported Santa tradition, preferring intimate local Christmas customs. The passage also notes regional counterparts,
including Russia’s Ded Moroz, Romania’s Moș Gerilă, Alpine folklore’s Krampus
</item 13>

<item 14>
The Gift of the Magi
Henry The Gift of the Magi public domain audiobook at LibriVox O'Henry's `` The Gift of the Magi '' : Common Core Exemplar from NEH 's EDSITEment `` The Gift of
the Magi '' study guide , teacher resources , themes , quotes ( hide ) O. Henry Short stories `` The Duplicity of Hargraves '' ( 1902 ) `` A Retrieved
Reformation '' ( 1903 ) `` The Cop and the Anthem '' ( 1904 ) `` The Gift of the Magi '' ( 1905 ) `` Conscience in Art '' ( 1907 ) `` The Last Leaf '' ( 1907 )
`` The Third Ingredient '' ( 1908 ) `` The Ransom of Red Chief '' ( 1910 ) `` Makes the Whole World Kin '' ( 1911 ) Novels Cabbages and Kings ( 1904 ) Story
collections The Four Million ( 1906 ) Roads of Destiny ( 1909 ) Whirligigs ( 1910 ) Waifs and Strays ( 1917 ) Related O. Henry Award William Sidney Porter House
O. Henry House and Museum O. Henry Hall O.
</item 14>

<item 15>
The text is an index of Christmas-related topics: Santa Claus and gift-bringers; traditions and celebrations worldwide; music, carols, books, films, poetry, and
television; modern customs, commerce, controversies, and seasonal events; and holiday food and drink. Examples include Advent wreaths, Las Posadas, Santa
trackers, Secret Santa, Christmas markets, *A Visit from St. Nicholas*, Black Friday, Wigilia, roast goose, mince pies, eggnog, and tama
</item 15>

<item 16>
Santa Claus
Nicholas '' where the author described him as an elf . Christmas Eve rituals Santa Claus waves to children from an annual holiday train in Chicago . In the
United States and Canada , children traditionally leave Santa a glass of milk and a plate of cookies ; in Britain and Australia , he is sometimes given sherry
or beer , and mince pies instead . In Denmark , Norway and Sweden , it is common for children to leave him rice porridge with cinnamon sugar instead . In
Ireland it is popular to give him Guinness or milk , along with Christmas pudding or mince pies . In Hungary , St. Nicolaus ( Mikulás ) comes on the night of 5
December and the children get their gifts the next morning . They get sweets in a bag if they were good , and a golden colored birch switch if not . On
Christmas Eve `` Little Jesus '' comes and gives gifts for everyone . In Slovenia , Saint Nicholas ( Miklavž ) also brings small gifts for good children on the
eve of 6 December .
</item 16>

<item 17>
Santa Claus
Stephen 's Day Sol Invictus Yule In Christianity Biblical Magi Adoration of the Magi Adoration of the Shepherds Advent Angel Gabriel Annunciation Annunciation
to the shepherds Baptism of the Lord Bethlehem Christingle Christmastide Epiphany Herod the Great Jesus Joseph Mary Massacre of the Innocents flight into Egypt
Nativity Fast Nativity of Jesus in art in later culture Nativity scene Saint Nicholas Star of Bethlehem Twelfth Night In folklore Badalisc La Befana Belsnickel
Caganer Christkind Ded Moroz Elves Father Christmas Grýla Jack Frost Joulupukki Knecht Ruprecht Korvatunturi Krampus Mikulás Miner 's figure Mrs. Claus Nisse /
Tomte North Pole Old Man Winter Olentzero Père Fouettard Père Noël Rudolph the Red - Nosed Reindeer Saint Lucy Santa 's reindeer Santa 's workshop Sinterklaas
Tió de Nadal Vertep Yule Cat Yule Lads Zwarte Piet Gift - bringers Saint Nicholas Santa Claus List of Christmas gift - bringers by country Traditions Advent
calendar Advent candle Advent wreath Boar 's Head Feast Candle arches Cards
</item 17>

<item 18>
Go Tell It on the Mountain (song)
Christmas Christmas Eve Children 's Day Boxing Day Nochebuena Saint Nicholas Day St. Stephen 's Day Sol Invictus Yule In Christianity Biblical Magi Adoration of
the Magi Adoration of the Shepherds Advent Angel Gabriel Annunciation Annunciation to the shepherds Baptism of the Lord Bethlehem Christingle Christmastide
Epiphany Herod the Great Jesus Joseph Mary Massacre of the Innocents flight into Egypt Nativity Fast Nativity of Jesus in art in later culture Nativity scene
Saint Nicholas Star of Bethlehem Twelfth Night In folklore Badalisc La Befana Belsnickel Caganer Christkind Ded Moroz Elves Father Christmas Grýla Jack Frost
Joulupukki Knecht Ruprecht Korvatunturi Krampus Mikulás Miner 's figure Mrs. Claus Nisse / Tomte North Pole Old Man Winter Olentzero Père Fouettard Père Noël
Rudolph the Red - Nosed Reindeer Saint Lucy Santa 's reindeer Santa 's workshop Sinterklaas Tió de Nadal Vertep Yule Cat Yule Lads Zwarte Piet Gift - bringers
Saint Nicholas Santa Claus List of
</item 18>

<item 19>
The Gift of the Magi
Henry Award William Sidney Porter House O. Henry House and Museum O. Henry Hall O. Henry 's Full House ( 1952 ) Strictly Business ( 1962 ) The Trust That Went
Bust Retrieved from `` https://en.wikipedia.org/w/index.php?title=The_Gift_of_the_Magi&oldid=816945958 '' Categories : 1906 short stories Christmas short
stories Irony Short stories by O. Henry Short stories adapted into films Works originally published in the New York World Hidden categories : Pages using
deprecated image syntax Articles with LibriVox links Talk Contents About Wikipedia Wikisource Deutsch فارسی 한국어 Հայերեն 日本 語 ਪੰਜਾਬੀ Português Русский Simple
English Slovenščina Tagalog Українська Tiếng Việt 中文 Edit links This page was last edited on 24 December 2017 , at 22 : 11 . Text is available under the
Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 19>

<item 20>
The Gift of the Magi
The Greek film directed by Ismene Daskarolis ( 2014 ) places it in the economical crisis of Greece today . The Mexican film Nosotros los pobres includes this
tale as a small sub-plot . There is also a Bulgarian short film adaptation known as `` Darovete na vlahvite '' ( 2013 ) directed by Ivan Abadjiev . An off -
Broadway musical version entitled The Gifts of the Magi premiered at Lamb 's Theatre in New York City in 1984 . Written by Mark St. Germain and Randy Courts ,
the play is regularly produced in schools and regional theaters . In 1955 , in The Honeymooners episode 13 of season 1 , `` ' Twas the Night Before Christmas ''
involves Ralph looking for the perfect present for Alice for Christmas . Without money , he pawns his prized bowling ball to buy her an expensive gift , only to
find out in the end that she bought him a custom bowling ball bag .
</item 20>
=== END ITEM id=b050ee28c716b550 ===

=== ITEM id=0bc54bc8ac190d3c ===
Gold sentences and facts:
Sentence 0: US Airways Flight 1549 was an Airbus A320-214 which, three minutes after takeoff from New York City's LaGuardia Airport on January 15, 2009, struck a flock of Canada geese just northeast of the George Washington Bridge and consequently lost all engine power.
  Fact 0.0: US Airways Flight 1549 was an Airbus A320-214.
  Fact 0.1: US Airways Flight 1549 took off from New York City's LaGuardia Airport.
  Fact 0.2: US Airways Flight 1549 took off on January 15, 2009.
  Fact 0.3: US Airways Flight 1549 struck a flock of Canada geese three minutes after takeoff.
  Fact 0.4: The bird strike happened just northeast of the George Washington Bridge.
  Fact 0.5: US Airways Flight 1549 consequently lost all engine power.
Sentence 1:  Unable to reach any airport, pilots Chesley Sullenberger and Jeffrey Skiles glided the plane to a ditching in the Hudson River off Midtown Manhattan.
  Fact 1.0: Pilots could not reach any airport.
  Fact 1.1: Pilots Chesley Sullenberger and Jeffrey Skiles glided the plane to a ditching in the Hudson River.
  Fact 1.2: The Hudson River ditching was off Midtown Manhattan.
Sentence 2: Chesley Burnett "Sully" Sullenberger III (born 1951) is an American retired airline captain celebrated for the January 15, 2009 water landing of US Airways Flight 1549 in the Hudson River off Manhattan after the plane was disabled by striking a flock of Canada geese immediately after takeoff; all 155 people aboard survived.
  Fact 2.0: Chesley Burnett "Sully" Sullenberger III was born in 1951.
  Fact 2.1: Chesley Sullenberger is an American retired airline captain.
  Fact 2.2: Chesley Sullenberger is celebrated for the January 15, 2009 water landing of US Airways Flight 1549 in the Hudson River off Manhattan.
  Fact 2.3: The plane was disabled by striking a flock of Canada geese immediately after takeoff.
  Fact 2.4: All 155 people aboard survived.

Retrieved items:
<item 1>
1955 Cincinnati mid-air collision
The 1955 Cincinnati mid-air collision occurred on January 12, 1955, when a Trans World Airlines Martin 2-0-2 on takeoff from Boone County Airport (now the
Cincinnati/Northern Kentucky International Airport) collided in mid-air with a privately owned Douglas DC-3 that had entered the airport's control space without
proper clearance.

 There were no survivors.
</item 1>

<item 2>
Miracle at the New Meadowlands
The Miracle at the New Meadowlands, also called "New Miracle at the New Meadowlands and "Miracle at the Meadowlands II" is the term used by sportscasters and
Philadelphia Eagles fans to refer to an improbable come-from-behind win by the Philadelphia Eagles over rival team the New York Giants at New Meadowlands
Stadium on December 19, 2010.

 The game was a crucial one in the context of the season, played between two divisional rivals in Week 15 of the 2010 NFL season.

 With just under eight minutes to play in the fourth quarter, the Eagles trailed the Giants by 21 points.

 They went on to score four unanswered touchdowns in the final seven minutes and 28 seconds of play, including a punt returned for a touchdown by DeSean Jackson
as time expired.

 Jackson became the first player in NFL history to win a game by scoring on a punt return as time expired.

 The win allowed the Eagles to progress to the 2010 NFL playoffs, where they lost to eventual Super Bowl champion Green Bay.
</item 2>

<item 3>
United Airlines Flight 736
United Airlines Flight 736 was a daily U.S. transcontinental passenger flight operated by United Airlines that crashed on April21, 1958, following a mid-air
collision.

 The aircraft assigned to Flight 736, a Douglas DC-7 airliner carrying 47 persons, was flying at cruise altitude above Clark County, Nevada, en route to a
stopover at Denver, Colorado, when it was struck by a United States Air Force fighter jet crewed by two pilots.

 The collision occurred at 8:30 a.m. in clear weather within a major commercial airway; both aircraft fell out of control from 21000 ft and crashed into
unpopulated desert terrain southwest of Las Vegas, Nevada.
</item 3>

<item 4>
US Airways Flight 1549
US Airways Flight 1549 was an Airbus A320-214 which, three minutes after takeoff from New York City's LaGuardia Airport on January 15, 2009, struck a flock of
Canada geese just northeast of the George Washington Bridge and consequently lost all engine power.

 Unable to reach any airport, pilots Chesley Sullenberger and Jeffrey Skiles glided the plane to a ditching in the Hudson River off Midtown Manhattan.

 All 155 people aboard were rescued by nearby boats and there were few serious injuries.
</item 4>

<item 5>
Chesley Sullenberger
Chesley Burnett "Sully" Sullenberger III (born 1951) is an American retired airline captain celebrated for the January 15, 2009 water landing of US Airways
Flight 1549 in the Hudson River off Manhattan after the plane was disabled by striking a flock of Canada geese immediately after takeoff; all 155 people aboard
survived.

 Sullenberger is an international speaker on airline safety and has helped develop new protocols for airline safety.

 He served as the co-chairman, along with First Officer Jeffrey Skiles, of the EAA's Young Eagles youth introduction-to-aviation program from 2009 to 2013.

 He retired from US Airways after 30 years as a commercial pilot on March 3, 2010.

 In May of the following year, Sullenberger was hired by CBS News as an Aviation and Safety Expert.
</item 5>

<item 6>
John Christiansen
John “Chris” Christiansen (May 1, 1923 － September 12, 1998) was the chief military test pilot for Lockheed California Company for over 30 years.

 He might be most known for having performed Lockheed S-3 Viking's maiden flight on January 21, 1972.

 His assignments also included the initial test flights of Lockheed P-3 Orion.

 Christiansen was born in Oslo, Norway in 1923 and became an American citizen in 1939.

 He later served in the U.S. Navy during World War II and the Korean Conflict.

 He began experimental flying for Lockheed Martin in 1953, and worked there until his retirement in 1984.

 He was a fellow at Society of Experimental Test Pilots.
</item 6>

<item 7>
Witmer Stone
Witmer Stone (September 22, 1866 – May 24, 1939) was an American ornithologist, botanist, and mammalogist, and was considered one of the last of the “great
naturalists.”

 Stone is remembered principally as an ornithologist.

 He was president of the American Ornithologists’ Union (AOU) 1920–23, and was editor of the AOU’s periodical "The Auk" 1912–1936.

 He spearheaded the production of the 4th edition of the AOU checklist, published in 1931.

 He worked for over 50 years in the Ornithology Department at the Academy of Natural Sciences of Philadelphia, eventually serving as Director of the
institution.

 Stone was one of the founding members of the Delaware Valley Ornithological Club (DVOC) in 1890 and was actively involved in the organization for the remainder
of his life.

 Stone was one of only two scientists (Joseph Grinnell was the other) to serve as president of both the AOU and the American Society of Mammalogists, and he
co-authored two popular books about mammals.
</item 7>

<item 8>
1948 Northwood mid-air collision
The 1948 Northwood mid-air collision took place on 4 July at 15:03 when a Douglas DC-6 of Scandinavian Airlines System (SAS) and an Avro York C.1 of the Royal
Air Force (RAF) collided in mid-air over Northwood in London, UK.

 All thirty-nine people aboard both aircraft were killed.

 It was SAS's first fatal aviation accident and was at the time the deadliest civilian aviation accident in the UK.

 It is still the deadliest mid-air collision in British history.
</item 8>

<item 9>
Pan Am Flight 806
Pan Am Flight 806 was an international scheduled flight from Auckland, New Zealand, to Los Angeles, California, with intermediate stops at Pago Pago, American
Samoa and Honolulu, Hawaii.

 On January 30, 1974, the Boeing 707 "Clipper Radiant" crashed on approach to Pago Pago International Airport, killing 87 passengers and ten crew members.
</item 9>

<item 10>
Lawrence Eagleburger
Lawrence Sidney Eagleburger (August 1, 1930 – June 4, 2011) was an American statesman and career diplomat, who served briefly as the Secretary of State under
President George H. W. Bush.

 Previously, he had served in lesser capacities under Presidents Richard Nixon, Jimmy Carter, and Ronald Reagan, and as Deputy Secretary of State under George
H. W. Bush.
</item 10>

<item 11>
Dennis Fimple
Dennis Clarke Fimple (November 11, 1940 – August 23, 2002) was an American character actor.

 He appeared in a variety of TV shows including "Here Come the Brides", "Petticoat Junction", "Matt Houston", "M*A*S*H", "Centennial", "Simon & Simon", "Sledge
Hammer!

", "Knight Rider", "Quantum Leap" and "ER".

 He also had roles in films such as "Truck Stop Women" (1974), "The Apple Dumpling Gang" (1975), "Mackintosh and T.J." (1975), "Stay Hungry" (1976), "King Kong"
(1976), "The Shadow of Chikara" (1977), "Goin' South" (1978), "The Wild Women of Chastity Gulch" (1982) and "Maverick" (1994), and shared the lead in
"Bootleggers" (1974) and "Creature from Black Lake" (1976).
</item 11>

<item 12>
ALM Flight 980
ALM Antillean Airlines Flight 980 was a flight scheduled to fly from John F. Kennedy International Airport in New York City to Princess Juliana International
Airport in St. Maarten, Netherlands Antilles, on 2 May 1970.

 After several unsuccessful landing attempts, the aircraft's fuel was exhausted and it made a forced water landing (ditching) in the Caribbean Sea 48 km (30 mi)
off St. Croix, with 23 fatalities and 40 survivors.

 The accident is one of a small number of intentional water ditchings of jet airliners.
</item 12>

<item 13>
Water landing
A water landing is, in the broadest sense, a landing on a body of water.

 Some aircraft such as floatplanes land on water as a matter of course.
</item 13>

<item 14>
US Airline Pilots Association
The US Airline Pilots Association (USAPA) was the collective bargaining agent for the majority former US Airways "East" pilots, and the minority former America
West Airlines "West" pilots.

 USAPA bullied its West pilots, and violated its duty to fairly represent them.

 USAPA was led by East pilot Mike Cleary.

 USAPA was formed by East pilots for the exclusive and immoral - if not illegal - purpose of attempting to renege upon the results of a binding arbitration into
which the East pilots had previously entered with the West pilots.

 After USAPA's dissolution, a number of East activists withheld millions of dollars from the entire membership.

 During the fair representation trial, USAPA used as courtroom witnesses East pilots Sully Sullenberger and Jeffrey Skiles of the infamous Hudson River flight
1549.

 Both witnesses testified in support of the discriminatory practices of USAPA, and why they felt justified in bullying, and attempting to break their arbitrated
agreement with the innocent West pilots.
</item 14>

<item 15>
Wayne W. Lambert
Wayne W. Lambert (born 1936) was an Air force Brigadier General (United States).

 He attended the United States Military Academy at West Point, New York, after already having served a year in the US Army.

 Lambert graduated from the Academy in 1959 and was commissioned a 2nd Lieutenant in the USAF that same year.

 He trained as a bomber pilot, receiving his Aviator badge in 1960.

 He has logged over 5,800 flying hours with the US Air Force.

 A seasoned combat veteran, Lambert flew over 225 combat missions in South East Asia as a B-52 crew member.

 He was awarded the Distinguished Flying Cross (United States) and received 10 awards of the Air Medal for his service during the Vietnamese War.

 After serving in a succession of lesser command positions, Lambert was promoted to the rank of Brigadier General in 1983, assuming command of the former
Strategic Air Command’s 7th Air Division, headquartered then at Ramstein Air Base in West Germany, and overseeing SAC operations throughout the European
theater.

 The Brigadier General retired from the US Air Force in 1989.
</item 15>

<item 16>
Atlantic Southeast Airlines Flight 2311
Atlantic Southeast Airlines Flight 2311 was a regularly scheduled commuter flight from Hartsfield–Jackson Atlanta International Airport to Glynco Jetport (since
renamed Brunswick Golden Isles Airport) in Brunswick, Georgia on April 5, 1991.

 The flight, operated using a twin-turboprop Embraer EMB 120 Brasilia, crashed just north of Brunswick while approaching the airport for landing.

 All 23 people aboard the plane were killed, including passengers Sonny Carter and John Tower.

 Four years later, another Embraer Brasilia of ASA crashed in the Georgia countryside in similar circumstances, with nine fatalities.
</item 16>

<item 17>
1965 Carmel mid-air collision
The 1965 Carmel mid-air collision occurred on December 4, 1965, when Eastern Air Lines Flight 853 (N6218C), a Lockheed Super Constellation en route from Boston
Logan International Airport to Newark International Airport, collided in mid-air with Trans World Airlines Flight 42 (N748TW), a Boeing 707-131B en route from
San Francisco International Airport to John F. Kennedy International Airport, over Carmel, New York, United States.
</item 17>

<item 18>
Charles J. Biddle (aviator)
Major Charles John Biddle (13 May 1890 – 22 March 1972) was an American aviator, attorney, and author.

 He was a flying ace during World War I.

 Postwar, he launched a career in law and wrote his memoirs.
</item 18>

<item 19>
Bird strike
A bird strike—sometimes called birdstrike, bird ingestion (for an engine), bird hit, or bird aircraft strike hazard (BASH)—is a collision between an airborne
animal (usually a bird or bat) and a manmade vehicle, especially an aircraft.

 The term is also used for bird deaths resulting from collisions with structures such as power lines, towers and wind turbines (see Bird-skyscraper collisions
and Towerkill).
</item 19>

<item 20>
1963 Aeroflot Tupolev Tu-124 Neva river ditching
The 1963 Aeroflot Tupolev Tu-124 Neva river ditching was a water landing by a Tupolev Tu-124 of the Soviet state airline "Aeroflot" (Moscow division).

 The aircraft took off from Tallinn-Ülemiste Airport (TLL) at 08:55 on 21 August with 45 passengers and 7 crew on board.

 The aircraft (registration number SSSR-45021) was built in 1962 and was scheduled to fly to Moscow–Vnukovo (VKO) under the command of 27-year-old captain
Victor Mostovoy.

 After takeoff the nose gear did not retract.

 Ground control diverted the flight to Leningrad (LED) – because of fog at Tallinn.
</item 20>
=== END ITEM id=0bc54bc8ac190d3c ===
