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

This file has 5 items.

=== ITEM id=31990c61b65164f5 ===
Gold sentences and facts:
Sentence 0: Starting at 500 million Population ( in billions ) 0.5 8 Year 1500 1804 1927 2024 Years elapsed 304 123 47 50
  Fact 0.0: The starting value is 500 million.
  Fact 0.1: The population values, in billions, are 0.5 and 8.
  Fact 0.2: The year values are 1500, 1804, 1927 and 2024.
  Fact 0.3: The years elapsed values are 304, 123, 47 and 50.

Retrieved items:
<item 1>
World population
However , after 2024 , it is unlikely that there will be another doubling of the global population in the 21st century . Historic chart showing the periods of
time the world population has taken to double , from 1700 to 2000 Starting at 500 million Population ( in billions ) 0.5 8 Year 1500 1804 1927 2024 Years
elapsed 304 123 47 50 Starting at 375 million Population ( in billions ) 0.375 0.75 1.5 6 Year 1171 1715 1881 1960 1999 Years elapsed 544 166 79 39
Overpopulation ( edit ) Main articles : Human overpopulation and Malthusian catastrophe Predictions of scarcity ( edit ) Greater Los Angeles lies on a coastal
mediterranean savannah with a small watershed that is able to support at most one million people on its own water ; as of 2015 , the area has a population of
over 18 million . Researchers predict that similar cases of resource scarcity will grow more common as the world population increases .
</item 1>

<item 2>
World population
Milestones by the billions ( edit ) Main article : World population milestones World population milestones in billions Population 5 6 7 8 9 Year 1804 1927 1960
1999 2011 2024 2042 Years elapsed -- -- 123 33 14 13 12 12 13 18 It is estimated that the world population reached one billion for the first time in 1804 . It
was another 123 years before it reached two billion in 1927 , but it took only 33 years to reach three billion in 1960 . Thereafter , the global population
reached four billion in 1974 , five billion in 1987 , six billion in 1999 and , according to the United States Census Bureau , seven billion in March 2012 . The
United Nations , however , estimated that the world population reached seven billion in October 2011 . According to current projections , the global population
will reach eight billion by 2024 , and will likely reach around nine billion by 2042 . Alternative scenarios for 2050 range from a low of 7.4 billion to a high
of more than 10.6 billion .
</item 2>

<item 3>
World population
The vertical axis is logarithmic and is in millions of people . Population size fluctuates at differing rates in differing regions . Nonetheless , population
growth is the long - standing trend on all inhabited continents , as well as in most individual states . During the 20th century , the global population saw its
greatest increase in known history , rising from about 1.6 billion in 1900 to over 6 billion in 2000 . A number of factors contributed to this increase ,
including the lessening of the mortality rate in many countries by improved sanitation and medical advances , and a massive increase in agricultural
productivity attributed to the Green Revolution . In 2000 , the United Nations estimated that the world 's population was growing at an annual rate of 1.14 % (
equivalent to around 75 million people ) , down from a peak of 88 million per year in 1989 . By 2000 , there were approximately ten times as many people on
Earth as there had been in 1700 .
</item 3>

<item 4>
World population
Early estimates for the population of the world date to the 17th century : William Petty in 1682 estimated world population at 320 million ( modern estimates
ranging close to twice this number ) ; by the late 18th century , estimates ranged close to one billion ( consistent with modern estimates ) . More refined
estimates , broken down by continents , were published in the first half of the 19th century , at 600 to 1000 million in the early 1800s and at 800 to 1000
million in the 1840s . Antiquity and Middle ages ( edit ) Main articles : Classical demography and Medieval demography Estimates of the population of the world
at the time agriculture emerged in around 10,000 BC have ranged between 1 million and 15 million . Even earlier , genetic evidence suggests humans may have gone
through a population bottleneck of between 1,000 and 10,000 people about 70,000 BC , according to the Toba catastrophe theory . By contrast , it is estimated
that around 50 -- 60 million people lived in the combined eastern and western Roman Empire in the 4th century AD .
</item 4>

<item 5>
World population
Projected figures vary depending on underlying statistical assumptions and the variables used in projection calculations , especially the fertility variable .
Long - range predictions to 2150 range from a population decline to 3.2 billion in the `` low scenario '' , to `` high scenarios '' of 24.8 billion . One
extreme scenario predicted a massive increase to 256 billion by 2150 , assuming the global fertility rate remained at its 1995 level of 3.04 children per woman
; however , by 2010 the global fertility rate had declined to 2.52 . There is no estimation for the exact day or month the world 's population surpassed one or
two billion . The points at which it reached three and four billion were not officially noted , but the International Database of the United States Census
Bureau placed them in July 1959 and April 1974 respectively . The United Nations did determine , and commemorate , the `` Day of 5 Billion '' on July 11 , 1987
, and the `` Day of 6 Billion '' on October 12 , 1999 . The Population Division of the United Nations declared the `` Day of 7 Billion '' to be October 31 ,
2011 .
</item 5>

<item 6>
World population
Improved material conditions led to the population of Britain increasing from 10 million to 40 million in the 19th century . The population of the United
Kingdom reached 60 million in 2006 . The United States saw its population grow from around 5.3 million in 1800 to 106 million in 1920 , exceeding 307 million in
2010 . The first half of the 20th century in Imperial Russia and the Soviet Union was marked by a succession of major wars , famines and other disasters which
caused large - scale population losses ( approximately 60 million excess deaths ) . After the collapse of the Soviet Union , Russia 's population declined
significantly -- from 150 million in 1991 to 143 million in 2012 -- but by 2013 this decline appeared to have halted . Many countries in the developing world
have experienced extremely rapid population growth since the early 20th century , due to economic development and improvements in public health . China 's
population rose from approximately 430 million in 1850 to 580 million in 1953 , and now stands at over 1.3 billion .
</item 6>

<item 7>
World population
The world population has grown by over four billion since the beginning of the Green Revolution , but food production has so far kept pace with population
growth . Most scholars believe that , without the Revolution , there would be greater levels of famine and malnutrition than the UN presently documents .
However , neo-Malthusians point out that fossil fuels provided the energy for the Green Revolution , in the form of natural gas - derived fertilizers , oil -
derived pesticides , and hydrocarbon - fueled irrigation , and that many crops have become so genetically uniform that a crop failure in any one country could
potentially have global repercussions . In 2004 , a meta - analysis of 70 quantitative studies estimating a sustainable limit to the world population generated
a meta - estimate of 7.7 billion people . Graph of the global human population from 10,000 BC to AD 2000 , from the US Census Bureau . The graph shows the
extremely rapid growth in the world population that has taken place since the 18th century . The human population has been growing rapidly since the mid-1800s .
</item 7>

<item 8>
World population
The transition from hyperbolic growth to slower rates of growth is related to the demographic transition . According to the Russian demographer Sergey Kapitsa ,
the world population grew between 67,000 BC and 1965 according to the following formula : N = C τ arccot ⁡ T 0 − T τ ( \ displaystyle N = ( \ frac ( C ) ( \ tau
) ) \ operatorname ( arccot ) ( \ frac ( T_ ( 0 ) - T ) ( \ tau ) ) ) where N is current population T is the current year C = ( 1.86 ± 0.01 ) 10 T = 2007 ± 1 τ
( \ displaystyle \ tau ) = 42 ± 1 Years for world population to double ( edit ) According to linear interpolation and extrapolation of UNDESA population
estimates , the world population has doubled , or will double , in the years listed in the tables below ( with two different starting points ) . During the 2nd
millennium , each doubling took roughly half as long as the previous doubling , fitting the hyperbolic growth model mentioned above .
</item 8>

<item 9>
World population
000 BC < 0.015 0 0 10,000 BC 8000 BC 5 6500 BC 5 5000 BC 5 4000 BC 7 3000 BC 14 2000 BC 27 1000 BC 50 7 33 9 500 BC 100 14 66 16 AD 1 200 23 141 28 1000 400 70
269 50 8 1500 458 86 243 84 39 1600 580 114 339 111 10 1700 682 106 436 125 10 1750 791 106 502 163 16 1800 1,000 107 656 203 24 7 1850 1,262 111 809 276 38 26
1900 1,650 133 947 408 74 82 6 1950 2,525 229 1,394 549 169 172 12.7 1955 2,758 254 1,534 577 193 187 14.
</item 9>

<item 10>
World population
758 254 1,534 577 193 187 14.2 1960 3,018 285 1,687 606 221 204 15.8 1965 3,322 322 1,875 635 254 219 17.5 1970 3,682 366 2,120 657 288 231 19.7 4,061 416 2,378
677 326 242 21.5 1980 4,440 478 2,626 694 365 254 23.0 1985 4,853 550 2,897 708 406 267 24.9 5,310 632 3,202 721 447 281 27.0 1995 5,735 720 3,475 728 487 296
29.1 2000 6,127 814 3,714 726 527 314 31.1 2005 6,520 920 3,945 729 564 329 33.4 6,930 1,044 4,
</item 10>
=== END ITEM id=31990c61b65164f5 ===

=== ITEM id=74f9111647b24d1d ===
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
For most bills , the recommendations of the committee are followed , although either house is free to accept or reject the action of the committee . Bills
reported favorably by a committee may be placed on a regular calendar ( the agenda of the deliberative body ) . Most of the work of the legislature is done by
committees . The legislature as a whole relies on its committees to report out only those bills deserving the consideration of the entire house . Through
standing committees , each bill is addressed by a group of members who have special knowledge of its subject . Some members of the legislature have expert
knowledge of particular subjects of legislation , and these members are usually placed on committees to take full advantage of this specialized knowledge . For
this reason , the legislature often accepts the final recommendations of its standing committees . As has been noted , however , the legislature does not
completely abdicate its responsibility for the consideration of pending bills . If the need arises , the members of either house can force a committee to take
action on a bill , or they can ignore the committee 's recommendations .
</item 1>

<item 2>
List of United States federal legislation
( edit ) Acts of Congress are published in the United States Statutes at Large . Volumes 1 through 18 , which have all the statutes passed from 1789 to 1875 ,
are available on - line at the Library of Congress , here . In the list below , statutes are listed by X Stat . Y , where X is the volume of the Statutes at
Large and Y is the page number , as well as either the chapter or Public Law number . See examples below . Sessions ( Sess. . ) and Chapters ( ch. . ) ( edit )
Each Congress has two to four sessions . Under the numbering system used from 1789 until 1957 , the Acts in each session are numbered sequentially as Chapters .
This numbering included both laws applicable to the general public and laws relating to specific individuals , e.g. , to grant pensions to disabled veterans .
Public laws ( edit ) Since 1957 , Acts of Congress related to the general public have been designated in the form : Public Law X-Y where X is the number of the
ordinal Congress and Y is the number of the chronological order of the public Act in that Congress .
</item 2>

<item 3>
State legislature (United States)
If the majority vote in favor of the bill , it is recorded as passed . Transmission to second house ( edit ) A bill that is passed in one house is transmitted ,
along with a formal message , to the other house . If the bill is not reported from committee or is not considered by the full house , the bill is defeated .
The house of origin , upon return of its amended bill , may take any one of several courses of action . It may concur in the amendment by the adoption of a
motion to that effect ; then the bill , having been passed by both houses in identical form , is ready for enrollment . Another possibility is that the house of
origin may adopt a motion to non-concur in the amendment , at which point the bill dies . Finally , the house of origin may refuse to accept the amendment but
request that a conference committee be appointed . The other house usually agrees to the request , and the presiding officer of each house appoints members to
the conference committee .
</item 3>

<item 4>
List of United States federal legislation
However , most executive branch and Judicial Branch regulations must originate in a congressional grant of power . See also : Executive orders of the President
; regulations of Executive branch departments and administrative agencies ; and the procedural rules of the federal courts . Contents ( hide ) 1 Publication of
the law 1.1 Statutes at Large ( Stat . ) 1.2 Sessions ( Sess . ) and Chapters ( ch . ) 1.3 Public laws 1.4 Examples 2 Congress of the Confederation 3 United
States Congress 3.1 1789 to 1901 : 1st through 56th Congresses 3.2 1901 to 2001 : 57th through 106th Congresses 3.3 2001 to present : 107th and subsequent
Congresses 4 See also 5 Sources 6 References Publication of the law ( edit ) Statutes at Large ( Stat. . ) ( edit ) Acts of Congress are published in the United
States Statutes at Large .
</item 4>

<item 5>
State legislature (United States)
If the governor does not approve of the bill , he or she may veto it . In the event of a veto , the governor returns the bill to the house in which it
originated , with a message explaining his or her objections and suggesting any amendments ( if applicable ) which might remove those objections . The bill is
then reconsidered , and if a simple majority of the members of both houses agrees to the proposed executive amendments , it is returned to the Governor , as he
or she revised it , for his or her signature . On the other hand , a simple majority of the members of each house can choose to approve a vetoed bill precisely
as the Legislature originally passed it , in which case it becomes a law over the governor 's veto . This is in contrast to the practice in most states and the
federal government , which require a two - thirds majority in both houses to override a governor 's veto . If the Governor fails to return a bill to the
legislative house in which it originated within a specified number of days after it was presented to him or her , it becomes a law without their signature .
</item 5>

<item 6>
List of United States federal legislation
MacMillan Reference Books ( December 2003 ) ISBN 0 - 02 - 865749 - 7 References ( edit ) Jump up ^ See , e.g. , Act of Aug. 11 , 1790 , ch. 44 , 6 Stat. 3 Jump
up ^ About Bills , Resolutions , and Laws United States Congress House of Representatives Senate ( 114th ← 115th → 116th ) Lists of congressional lists Members
and leaders Members Current By length of service Freshmen Youngest members Resident Commissioner of Puerto Rico Delegates Senate Current by seniority Dean of
the Senate Former U.S. Senators living Earliest serving Earliest living Expelled or censured Classes Born outside the U.S. House Current by seniority Dean of
the House Former U.S. Representatives living Oldest living Earliest serving Expelled , censured ,
</item 6>

<item 7>
List of United States federal legislation
This numbering is continuous across sessions of Congress and does not include acts relating to individuals , which are analogously given Private Law X-Y
designations . ( From 1901 to 1957 , the Statutes at Large listed both a chapter and a Public / Private number for each act ) See examples below. There are many
laws . Examples ( edit ) The Militia Act of 1862 of July 17 , 1862 , Sess. 2 , ch. 201 , was the 201st Act of the second session of the 37th Congress . The
National Banking Act of February 25 , 1863 , Sess. 3 , ch. 58 , was the 58th Act of the third session of the 37th Congress . The Global Anti-Semitism Review Act
of 2004 of October 16 , 2004 , Pub. L. 108 -- 332 , 118 Stat. 1282 , was the 332nd Act of Congress ( statute ) passed in the 108th Congress . It can be found in
volume 118 of the U.S. Statutes at Large , starting at page 1282 .
</item 7>

<item 8>
List of United States federal legislation
List of United States federal legislation - wikipedia List of United States federal legislation Jump to : navigation , search This article includes a list of
references , but its sources remain unclear because it has insufficient inline citations . Please help to improve this article by introducing more precise
citations. ( April 2016 ) ( Learn how and when to remove this template message ) See also : Category : United States federal legislation This is a chronological
, but still incomplete , list of United States federal legislation . Congress has enacted approximately 200 -- 600 statutes during each of its 115 biennial
terms , so that more than 20,000 statutes have been enacted since 1789 . At the federal level in the United States , legislation ( i.e. , `` statutes '' or ``
statutory law '' ) consists exclusively of Acts passed by the Congress of the United States and its predecessor , the Continental Congress , that were either
signed into law by the President or passed by Congress after a presidential veto . Legislation is not the only source of regulations with the force of law .
However , most executive branch and Judicial Branch regulations must originate in a congressional grant of power .
</item 8>

<item 9>
State legislature (United States)
Conference committees ( edit ) A conference committee is often empaneled to discuss the points of difference between the two houses ' versions of the same bill
, and tries to reach an agreement between them so that the identical bill can be passed by both houses . If an agreement is reached and if both houses adopt the
conference committee 's report , the bill is passed . If either house refuses to adopt the report of the conference committee , a motion may be made for further
conference . If a conference committee is unable to reach an agreement , it may be discharged , and a new conference committee may be appointed . Some highly
controversial bills may be referred to several different conference committees . If an agreement is never reached in conference prior to the end of the
legislative session , the bill is lost . When a bill has passed both houses in identical form , it is then ready for transmittal to the Governor . Presentation
to the governor ( edit ) Once a bill reaches the governor , he or she may sign it , which completes its enactment into law . From this point , the bill becomes
an act , and remains the law of the state unless repealed by legislative action , or overturned by a court decision .
</item 9>

<item 10>
State legislature (United States)
Upon introduction , a bill is usually read by its title only , constituting the first reading of the bill . Because a bill is usually read by title only , it is
important that the title give the members notice of the subject matter contained in the bill . Committees ( edit ) General information ( edit ) As with other
legislative bodies throughout the world , U.S. state legislatures operate mainly through committees when considering proposed bills . Thus , committee action is
probably the most important phase of the legislative process . Most bills can not be enacted into law until it has been referred to , acted upon by , and
returned from , a standing committee in each house . Reference to committee usually follows the first reading of the bill . Each committee is set up to consider
bills relating to a particular subject . Standing committees are charged with the important responsibility of examining bills and recommending action to the
Senate or House . Often on days when a legislature is not in session , the committees of each house meet and consider the bills that have been referred to them
to decide if the assigned bills should be reported for further action .
</item 10>
=== END ITEM id=74f9111647b24d1d ===

=== ITEM id=4e9895dccf7e4202 ===
Gold sentences and facts:
Sentence 0: Wenling (Wenling dialect: Uen-lin Zy ] ; ) is a coastal county-level city in the municipal region of Taizhou, in southeastern Zhejiang province, China.
  Fact 0.0: Wenling is a coastal county-level city.
  Fact 0.1: Wenling is in the municipal region of Taizhou.
  Fact 0.2: Taizhou is in southeastern Zhejiang province.
  Fact 0.3: Wenling is in China.
  Fact 0.4: In the Wenling dialect, Wenling is called Uen-lin Zy.
Sentence 1: Ruili (; Burmese: ရွှေလီ ; Thai: เมืองมาว ) is a county-level city of Dehong Prefecture, in the west of Yunnan province, People's Republic of China.
  Fact 1.0: Ruili is a county-level city of Dehong Prefecture.
  Fact 1.1: Ruili is in the west of Yunnan province.
  Fact 1.2: Yunnan province is in the People's Republic of China.
  Fact 1.3: Ruili's Burmese name is ရွှေလီ.
  Fact 1.4: Ruili's Thai name is เมืองมาว.

Retrieved items:
<item 1>
Changle District
(, Foochow Romanized: Diòng-lŏ̤h) is a district located in eastern Fujian province, China.

 Administered by Fuzhou, it occupies a land area of 648 km2 and a sea area of 1327 km2 .

 Changle was established in the sixth year of Emperor Wu-De (623 AD) during the Tang Dynasty, and it became a county-level city on February 18, 1994.

 The district faces East China Sea and is connected to Mawei district by the Min River.

 Due to an increase in businesses, the province is now one of the richest province in China.

 The city was upgraded into a district on August 2017 by a government proposal.
</item 1>

<item 2>
Fuzhoucheng
Fuzhou, also Fuzhoucheng () is a town under the administration of Wafangdian City, in southern Liaoning province, China.

 It lies at the intersection of China National Highway 202 and Liaoning Provincial Highway 313, 57 km north by road from Pulandian.

 Dahe Reservoir is located several kilometres to the east.

 There is a 74,132 acres (30,000 hectares) bird reserve nearby with species such as Swan goose and Hooded crane about 15 km southwest of the town.

 , it has 2 residential communities (社区) and 14 villages under its administration.
</item 2>

<item 3>
Wanding Border Economic Cooperation Zone
Wanding Border Economic Cooperation Zone (WTBECZ) is a Chinese State Council-approved Industrial Park based in Wanding Town, Ruili City, Dehong Prefecture,
Yunnan, China, founded in 1992 and was established to promote trade between China and Myanmar.

 The zone spans 6 km sq. and is focuses on developing trading, processing, agriculture resources and tourism.
</item 3>

<item 4>
Yandang Mountains
Yandang Mountains or Yandangshan (Chinese:  雁蕩山 ,  雁荡山 ,  "Yàndàng Shān",  "Wild Goose Pond Mountain(s)") refers, in the broad sense, to a coastal mountain
range in southeastern Zhejiang province in eastern China, covering much of the prefecture-level city of Wenzhou (from Pingyang County in the south to Yueqing
County in the northeast) and extending to the county-level city of Wenling in Taizhou prefecture.

 The mountain range is divided in two by the Oujiang River, the two parts being the North Yandang and South Yandang.

 More narrowly, Yandangshan is also used more narrowly to refer to Mount Yandang , a specific part of the North Yandang around an ancient caldera near a small
town of the same name (雁荡镇 , "Yàndàng Zhèn").

 The highest peaks of North Yandang are located here, and this is also the main tourist spot.
</item 4>

<item 5>
Pulandian District
Pulandian District () is one of the seven districts under the administration of Dalian, located in the south of Liaoning province, People's Republic of China.

 Its area is 2769.90 km² and its permanent population as of 2010 is 741,230.

 The district borders the prefecture-level city of Yingkou to the north.
</item 5>

<item 6>
Wenling
Wenling (Wenling dialect: Uen-lin Zy ] ; ) is a coastal county-level city in the municipal region of Taizhou, in southeastern Zhejiang province, China.

 It borders Luqiao and Huangyan to the north, Yuhuan to the south, Yueqing to the west, looks out to the East China Sea to the east.

 Wenling locates on 28°22'N, 121°21'E, approximately 300 km south of Shanghai.
</item 6>

<item 7>
Dongtai
Dongtai () is a coastal county-level city under the administration of Yancheng, Jiangsu province, China.

 It has a population of roughly 1,170,000 estimated for 2007.

 Out of the total population, about 260,000 live in the Dongtai urban core, others are distributed in the 23 suburban towns and rural regions (Some famous towns
include Touzao, Anfeng, Qingdong, Sancang, Qianggang, Fu'an, Tangyang, etc.).

 With some Yellow Sea coast, it borders the prefecture-level cities of Nantong to the south and Taizhou to the west, and is the southernmost county-level
division of Yancheng.
</item 7>

<item 8>
Dali–Ruili Railway
The Dali–Ruili Railway or Darui Railway (), is a single-track electrified railroad under construction in Yunnan Province of Southwest China.

 The line is slated to run 336.39 km from Dali in central Yunnan to Ruili in southwestern Yunnan on the border with Myanmar.

 The line traverses rugged terrain, and bridges and tunnels will account for 75% of the total track length, including a 36-km tunnel through the Gaoligong
Mountains.

 Construction began in May 2011 and is scheduled to take six years.

 Cities and towns along route include Dali, Yangbi Yi Autonomous County, Yongping County, Baoshan, Mang City (also known as Mangshi or Dehong) and Ruili.
</item 8>

<item 9>
Taiyang Subdistrict
Taiyang Subdistrict () is a subdistrict of Wafangdian, Dalian District, Liaoning, China.

 It is based around the small town of Taiyang, Taiyangsheng or Taiyangshengxiang, which lies 19 kilometres east by road of Fuzhou, 64 kilometres north by road
from Pulandian.

 To the east is the DFM reservoir.
</item 9>

<item 10>
Xingcheng
Xingcheng (), former name Ningyuan (宁远), is a county-level city of southwest Liaoning province, China, with a population of approximately 140,000 urban
inhabitants, and is located on the Liaodong Bay, i.e. the northern coast of the Bohai Sea.

 Currently under the administration of Huludao City, the area is steeped in history, and contains one of the best preserved Ming Dynasty towns in China, as well
as functioning as a laidback summer resort.
</item 10>

<item 11>
Dafeng, Yancheng, is a coastal Jiangsu district with 112 km of shoreline, a salt-making history, protected ecosystems, and China’s largest Père David’s deer
reserve. Changle, Fuzhou, Fujian, has extensive land and sea areas, Tang-era origins, and became a district in 2017. Fuzhoucheng is a Liaoning town near
highways, a reservoir, and a bird reserve. Jiangyin dialect is a Taihu Wu
</item 11>

<item 12>
Kaiyuan, Liaoning
Kaiyuan () is a county-level city in the northeast of Liaoning, People's Republic of China, bordering Jilin for a small section to the north.

 It is under the administration of Tieling City, the centre of which lies 33 km to the southwest.
</item 12>

<item 13>
Linzhou, Henan
Linzhou (), formerly Lin County (林县), is a county-level city in Anyang, Henan, China.

 Adjacent to Shanxi Province and Hebei Province, it is located in the north of Henan Province and at the eastern foot of the Taihang Mountains.

 It covers an area of 2046 square kilometers and has a population of about one million.
</item 13>

<item 14>
Entries describe Chinese and Korean places, people, and organizations: Pungdo is an inhabited Yellow Sea island in Ansan, South Korea. Liaoning locations
include Pulandian (2,770 km²; 741,230 people), Longkou (620,000), Kaiyuan, Qinghe District, Shuangta, Taiyang, Xingcheng, and Kaiyuan West station. Politicians
Du Zheheng (1910–75), Liaoning’s first governor
</item 14>

<item 15>
Ruili
Ruili (; Burmese: ရွှေလီ ; Thai: เมืองมาว ) is a county-level city of Dehong Prefecture, in the west of Yunnan province, People's Republic of China.

 It is a major border crossing between China and Myanmar, with the town of Muse located across the border.
</item 15>

<item 16>
G56 Hangzhou–Ruili Expressway
The Hangzhou–Ruili Expressway (), commonly referred to as the "Hangrui Expressway" () is an expressway in China that connects the cities of Hangzhou, Zhejiang,
and Ruili, Yunnan, a city on the border with Burma.

 When complete, it will be 2935 km in length.
</item 16>

<item 17>
Daying County
Daying County () is a county of Sichuan province, China, under the administration of Suining City and in the central part of the Sichuan Basin.

 In 2002, it had a population of 520,000 residing in an area of 703 km2 .

 Daying is remarkable for being the home of the "Chinese Dead Sea", a tourist attraction that is based on a salt lake with 9 times the salinity of the ocean and
which constitutes the largest indoor water park in China.

 The G42 Shanghai–Chengdu Expressway and Dazhou–Chengdu Railway (达成铁路) traverses east–west through the entire length of the county.
</item 17>

<item 18>
Shanxi–Henan–Shandong Railway
The Shanxi–Henan–Shandong Railway () or the Jinyulu Railway, also known as the Shanxi South Central Railway or the Watang–Rizhao Railway, is an electrified
double-track heavy freight railway across northern China.

 The line runs 1260 km from the village of Watang in Lüliang, Shanxi Province to the port of Rizhao in Shandong Province, and is named after the three provinces
through which it passes Jin (Shanxi), Yu (Henan) and Lu (Shandong).

 The line is the world's longest heavy freight railway and is designed to facilitate the export of coal from Shanxi to overseas markets.

 The line can accommodate train speeds of up to 120 km/h .
</item 18>

<item 19>
Longkou
Longkou (), formerly Huang County (), is a port city in northeastern Shandong province, China, facing the Bohai Sea to the north and the Laizhou Bay to the
west.

 Longkou, a county-level city, is administered by the prefecture-level city of Yantai.

 The total population of Longkou is 620,000.
</item 19>

<item 20>
Ruili Border Economic Cooperation Zone
Ruili Border Economic Cooperation Zone (RLBECZ) is a Chinese State Council-approved Industrial Park based in Ruili City, Dehong Prefecture, Yunnan, China,
founded in 1992 and was established to promote trade between China and Myanmar.

 The zone connects Ruili with Man-wing City.
</item 20>
=== END ITEM id=4e9895dccf7e4202 ===

=== ITEM id=69a4a2df6bc04379 ===
Gold sentences and facts:
Sentence 0: Barbara Eden as Stella Johnson , a widowed cosmetics salesperson with a young daughter , whose joie de vivre , her principles , and her individuality anger most of the powerful people in town and on the Parent Teachers Association board . She inevitably becomes PTA president after embarrassing Flora , the snobby former President and her equally snobby friends . Ronny Cox as Willis `` Will '' Newton , a wealthy member of the PTA who does n't agree with Flora and her snobby allies and is in love with Stella . He and Stella get married at the end of the movie . Nanette Fabray as Alice Finley , Stella 's best friend and co-conspirator against the snobs of Harper Valley . She owns and operates the La Moderne Beauty Shop . Louis Nye as Kirby Baker , a local real estate agent who is allied with Flora and her friends . Notorious for being a lecherous playboy and infamous for impregnating his secretaries , one of whom , Gladys Wilmot , left town to see an abortionist in Cincinnati . As part of a plan to discredit Stella , he tries to foreclose on Stella 's house , which infuriates her . He then gets arrested and jailed for attacking Myrna Wong , a friend of Stella 's , who rebuffs his advances , throwing him by use of martial arts and destroying the office . John Fiedler as Bobby Taylor , a man on the PTA who lusts after Stella . Overly dominated by his wife , Holly . Although open to allow Stella to speak , he is not above having a fellow PTA board member kidnapped to commit election fraud . He was arrested for indecent exposure after being set up by Stella . Ron Masak as Herbie Maddox , the head bartender at Kelly 's bar , and Stella 's ally against Flora and her friends . He has a crush on Stella , and is one of her friends . Clint Howard as Corley , a young delivery person , who works for the local florist shop , who brings Stella flowers from Will . Susan Swift as Dee Johnson , Stella 's 14 - year - old daughter , who is threatened with expulsion from school if her mother does n't conform to the way the PTA wants her to behave . She has a hand in assisting her mother and Alice with one of their revenge schemes . She loses her braces , gets a makeover , and ends up with a boyfriend , Carlyle . Pat Paulsen as Otis Harper , the descendant of the founding family of Harper Valley . A PTA member who is allied with Flora and her friends . Has a tendency to drink all the time , which annoys his wife , Bertha . He had a stampede of elephants , painted pink , stormed through his house , destroying it . Amzie Strickland as Shirley Thompson , a member of the PTA board who tends to drink a lot of gin . Though she is allied with Flora and her friends , she is one of four PTA members ( Will , Skeeter and Holly Taylor are the others ) who are spared any retribution from Stella . She was seen as the most sympathetic of the board , as she tended to be more manipulated as opposed to being manipulative . It was never revealed whether or not she retained her seat on the PTA , but it is presumed that she became more sympathetic towards Stella as she was seen waving goodbye at Olive as she was being arrested . Bob Hastings as Skeeter Duggan , a member of the PTA board , and the town 's Notary public who is sympathetic to Stella . He is kidnapped by Dutch and Tex at Flora Simpson Reilly 's orders . Audrey Christie as Flora Simpson - Reilly , The movie 's main antagonist . She is the pompous and extremely snobbish president of the PTA board who thoroughly despises Stella ( who defeats her for president at the end of the movie ) and all she stands for . So desperate is she to retain her power and prestige in the community that she has a fellow member of the PTA ( Skeeter Duggan ) kidnapped so she and her allies can commit election fraud . She is embarrassed when her permanent set is destroyed by a hair depilatory at the beauty salon . Molly Dodd as Olive Glover , the recording secretary of the PTA who is a gambling addict . Clearly the most corrupt and most vindictive member of the PTA board , she is eventually arrested for embezzlement after having a load of hay and horse manure dumped on top of her . She is the one who initially angers Stella by sending her the letter denouncing her , and tries to get Dee 's friend , Mavis , arrested for embezzlement . Fay DeWitt as Willamae Jones , a snide biology teacher at the junior high school who is also a member of the PTA . She makes no secret of the fact that she favors the Reilly twins , due to the connections between her and Flora . Notorious for being a nymphomaniac ( though she hides it under a prim - and - proper façade ) , she is caught in flagrante delicto with Barney Crunk , the town 's mailman , on film . DeVera Marcus as Holly Taylor , Bobby 's obviously overbearing wife , who tends to drink a lot when Bobby is out of town , and does n't approve of Bobby 's lusting , or of anything else he does ( this is different from the character in the song , who `` seems to use a lot of ice whenever ( her husband ) 's away '' , implying adultery with the iceman ) . However , despite her ties to Flora and her scheming friends , she , like Shirley Thompson , is spared any retribution from Stella , due to Stella refusing to date Bobby . Louise Foley as Mavis , Dee Johnson 's best friend , who is nearly framed for a crime she did not commit by the vindictive Olive Glover . Brian Cook as Carlyle , a popular track star who chooses Dee , after she gets a makeover , and angers Bettina Reilly in the process . Laura Teige as Bettina Reilly , One of Flora 's twin granddaughters , who wants to be with Carlyle , and is jealous when he chooses Dee over her . She tends to be as snotty as her grandmother . Jan Teige as Edwina Reilly , Bettina 's twin sister , who is just as snotty as her . Irene Yah - Ling Sun as Myrna Wong , a friend of Stella 's who is a judo expert ; she is assaulted by Kirby Baker ( after leading him on ; she destroys him and his office in retaliation ) and has him sent to jail for assault . Tobias Anderson as `` Cranky '' Barney Crunk , the town 's nosy mailman who had the bad habit of peeking in everyone 's mail . He is caught in flagrante delicto on film with Willamae Jones . Royce D. Applegate as Dutch , one of two kidnappers who abduct Skeeter Duggan at Flora Simpson - Reilly 's orders . J.J. Barry as Tex , the mastermind of the kidnap plot to get Skeeter Duggan out of the way so Flora Simpson - Reilly and her friends could commit election fraud . He and his accomplice Dutch are arrested and the two of them rat out Flora and her friends on their scheme . Pitt Herbert as Henry Reilly , Flora 's overly dominated husband and grandfather to Edwina and Bettina . Henry is wealthy , but is very weak - willed and is known for acquiescing to his wife 's schemes . Arlen Stuart as Bertha Harper , wife of Otis Harper , who gets annoyed by her husband 's continual drinking . She is terrified when her house is destroyed by pink - painted elephants .
  Fact 0.0: Barbara Eden plays Stella Johnson.
  Fact 0.1: Stella Johnson is a widowed cosmetics salesperson.
  Fact 0.2: Stella Johnson has a young daughter.
  Fact 0.3: Stella Johnson's joie de vivre angers most of the powerful people in town and on the Parent Teachers Association board.
  Fact 0.4: Stella Johnson's principles anger most of the powerful people in town and on the Parent Teachers Association board.
  Fact 0.5: Stella Johnson's individuality angers most of the powerful people in town and on the Parent Teachers Association board.
  Fact 0.6: Stella Johnson inevitably becomes PTA president after embarrassing Flora, the snobby former President.
  Fact 0.7: Stella Johnson inevitably becomes PTA president after embarrassing Flora's equally snobby friends.
  Fact 0.8: Ronny Cox plays Willis 'Will' Newton.
  Fact 0.9: Will Newton is a wealthy member of the PTA.
  Fact 0.10: Will Newton does not agree with Flora.
  Fact 0.11: Will Newton does not agree with Flora's snobby allies.
  Fact 0.12: Will Newton is in love with Stella.
  Fact 0.13: Will Newton and Stella get married at the end of the movie.
  Fact 0.14: Nanette Fabray plays Alice Finley.
  Fact 0.15: Alice Finley is Stella's best friend.
  Fact 0.16: Alice Finley is Stella's co-conspirator against the snobs of Harper Valley.
  Fact 0.17: Alice Finley owns the La Moderne Beauty Shop.
  Fact 0.18: Alice Finley operates the La Moderne Beauty Shop.
  Fact 0.19: Louis Nye plays Kirby Baker.
  Fact 0.20: Kirby Baker is a local real estate agent.
  Fact 0.21: Kirby Baker is allied with Flora and her friends.
  Fact 0.22: Kirby Baker is notorious for being a lecherous playboy.
  Fact 0.23: Kirby Baker is infamous for impregnating his secretaries.
  Fact 0.24: Gladys Wilmot is one of Kirby Baker's secretaries.
  Fact 0.25: Kirby Baker impregnated Gladys Wilmot.
  Fact 0.26: Gladys Wilmot left town to see an abortionist in Cincinnati.
  Fact 0.27: As part of a plan to discredit Stella, Kirby Baker tries to foreclose on Stella's house.
  Fact 0.28: Stella is infuriated by Kirby Baker's attempt to foreclose on her house.
  Fact 0.29: Kirby Baker gets arrested and jailed for attacking Myrna Wong.
  Fact 0.30: Myrna Wong is a friend of Stella's.
  Fact 0.31: Myrna Wong rebuffs Kirby Baker's advances.
  Fact 0.32: Myrna Wong throws Kirby Baker by use of martial arts.
  Fact 0.33: Myrna Wong destroys Kirby Baker's office.
  Fact 0.34: John Fiedler plays Bobby Taylor.
  Fact 0.35: Bobby Taylor is a man on the PTA.
  Fact 0.36: Bobby Taylor lusts after Stella.
  Fact 0.37: Bobby Taylor is overly dominated by his wife, Holly.
  Fact 0.38: Bobby Taylor is open to allowing Stella to speak.
  Fact 0.39: Bobby Taylor is not above having a fellow PTA board member kidnapped to commit election fraud.
  Fact 0.40: Bobby Taylor was arrested for indecent exposure.
  Fact 0.41: Bobby Taylor was set up by Stella.
  Fact 0.42: Ron Masak plays Herbie Maddox.
  Fact 0.43: Herbie Maddox is the head bartender at Kelly's bar.
  Fact 0.44: Herbie Maddox is Stella's ally against Flora and her friends.
  Fact 0.45: Herbie Maddox has a crush on Stella.
  Fact 0.46: Herbie Maddox is one of Stella's friends.
  Fact 0.47: Clint Howard plays Corley.
  Fact 0.48: Corley is a young delivery person.
  Fact 0.49: Corley works for the local florist shop.
  Fact 0.50: Corley brings Stella flowers from Will.
  Fact 0.51: Susan Swift plays Dee Johnson.
  Fact 0.52: Dee Johnson is Stella's 14-year-old daughter.
  Fact 0.53: Dee Johnson is threatened with expulsion from school if her mother does not conform to the way the PTA wants her to behave.
  Fact 0.54: Dee Johnson has a hand in assisting her mother and Alice with one of their revenge schemes.
  Fact 0.55: Dee Johnson loses her braces.
  Fact 0.56: Dee Johnson gets a makeover.
  Fact 0.57: Dee Johnson ends up with a boyfriend, Carlyle.
  Fact 0.58: Pat Paulsen plays Otis Harper.
  Fact 0.59: Otis Harper is the descendant of the founding family of Harper Valley.
  Fact 0.60: Otis Harper is a PTA member allied with Flora and her friends.
  Fact 0.61: Otis Harper has a tendency to drink all the time.
  Fact 0.62: Otis Harper's drinking annoys his wife, Bertha.
  Fact 0.63: Otis Harper had a stampede of pink-painted elephants storm through his house.
  Fact 0.64: The stampede of pink-painted elephants destroyed Otis Harper's house.
  Fact 0.65: Amzie Strickland plays Shirley Thompson.
  Fact 0.66: Shirley Thompson is a member of the PTA board.
  Fact 0.67: Shirley Thompson tends to drink a lot of gin.
  Fact 0.68: Shirley Thompson is allied with Flora and her friends.
  Fact 0.69: Shirley Thompson is one of four PTA members spared any retribution from Stella.
  Fact 0.70: The other three PTA members spared any retribution from Stella are Will, Skeeter and Holly Taylor.
  Fact 0.71: Shirley Thompson was seen as the most sympathetic member of the board.
  Fact 0.72: Shirley Thompson tended to be more manipulated than manipulative.
  Fact 0.73: It was never revealed whether Shirley Thompson retained her seat on the PTA.
  Fact 0.74: It is presumed that Shirley Thompson became more sympathetic towards Stella.
  Fact 0.75: Shirley Thompson was seen waving goodbye at Olive as Olive was being arrested.
  Fact 0.76: Bob Hastings plays Skeeter Duggan.
  Fact 0.77: Skeeter Duggan is a member of the PTA board.
  Fact 0.78: Skeeter Duggan is the town's Notary public.
  Fact 0.79: Skeeter Duggan is sympathetic to Stella.
  Fact 0.80: Dutch and Tex kidnap Skeeter Duggan at Flora Simpson-Reilly's orders.
  Fact 0.81: Audrey Christie plays Flora Simpson-Reilly.
  Fact 0.82: Flora Simpson-Reilly is the movie's main antagonist.
  Fact 0.83: Flora Simpson-Reilly is the pompous and extremely snobbish president of the PTA board.
  Fact 0.84: Flora Simpson-Reilly thoroughly despises Stella.
  Fact 0.85: Stella defeats Flora Simpson-Reilly for president at the end of the movie.
  Fact 0.86: Flora Simpson-Reilly despises all that Stella stands for.
  Fact 0.87: Flora Simpson-Reilly is desperate to retain her power and prestige in the community.
  Fact 0.88: Flora Simpson-Reilly has a fellow PTA member, Skeeter Duggan, kidnapped so she and her allies can commit election fraud.
  Fact 0.89: Flora Simpson-Reilly is embarrassed when her permanent set is destroyed by a hair depilatory at the beauty salon.
  Fact 0.90: Molly Dodd plays Olive Glover.
  Fact 0.91: Olive Glover is the recording secretary of the PTA.
  Fact 0.92: Olive Glover is a gambling addict.
  Fact 0.93: Olive Glover is clearly the most corrupt and most vindictive member of the PTA board.
  Fact 0.94: Olive Glover is eventually arrested for embezzlement after having a load of hay and horse manure dumped on top of her.
  Fact 0.95: Olive Glover initially angers Stella by sending her the letter denouncing her.
  Fact 0.96: Olive Glover tries to get Dee's friend, Mavis, arrested for embezzlement.
  Fact 0.97: Fay DeWitt plays Willamae Jones.
  Fact 0.98: Willamae Jones is a snide biology teacher at the junior high school.
  Fact 0.99: Willamae Jones is a member of the PTA.
  Fact 0.100: Willamae Jones favors the Reilly twins.
  Fact 0.101: Willamae Jones favors the Reilly twins due to the connections between her and Flora.
  Fact 0.102: Willamae Jones is notorious for being a nymphomaniac.
  Fact 0.103: Willamae Jones hides being a nymphomaniac under a prim-and-proper facade.
  Fact 0.104: Willamae Jones is caught in flagrante delicto with Barney Crunk, the town's mailman, on film.
  Fact 0.105: DeVera Marcus plays Holly Taylor.
  Fact 0.106: Holly Taylor is Bobby's obviously overbearing wife.
  Fact 0.107: Holly Taylor tends to drink a lot when Bobby is out of town.
  Fact 0.108: Holly Taylor does not approve of Bobby's lusting.
  Fact 0.109: Holly Taylor does not approve of anything else Bobby does.
  Fact 0.110: The Holly Taylor character differs from the character in the song, who seems to use a lot of ice whenever her husband is away, implying adultery with the iceman.
  Fact 0.111: Holly Taylor has ties to Flora and her scheming friends.
  Fact 0.112: Holly Taylor, like Shirley Thompson, is spared any retribution from Stella.
  Fact 0.113: Stella spares Holly Taylor due to Stella refusing to date Bobby.
  Fact 0.114: Louise Foley plays Mavis.
  Fact 0.115: Mavis is Dee Johnson's best friend.
  Fact 0.116: Mavis is nearly framed for a crime she did not commit by the vindictive Olive Glover.
  Fact 0.117: Brian Cook plays Carlyle.
  Fact 0.118: Carlyle is a popular track star.
  Fact 0.119: Carlyle chooses Dee after she gets a makeover.
  Fact 0.120: Carlyle's choice of Dee angers Bettina Reilly in the process.
  Fact 0.121: Laura Teige plays Bettina Reilly.
  Fact 0.122: Bettina Reilly is one of Flora's twin granddaughters.
  Fact 0.123: Bettina Reilly wants to be with Carlyle.
  Fact 0.124: Bettina Reilly is jealous when Carlyle chooses Dee over her.
  Fact 0.125: Bettina Reilly tends to be as snotty as her grandmother.
  Fact 0.126: Jan Teige plays Edwina Reilly.
  Fact 0.127: Edwina Reilly is Bettina's twin sister.
  Fact 0.128: Edwina Reilly is just as snotty as Bettina.
  Fact 0.129: Irene Yah-Ling Sun plays Myrna Wong.
  Fact 0.130: Myrna Wong is a friend of Stella's.
  Fact 0.131: Myrna Wong is a judo expert.
  Fact 0.132: Myrna Wong is assaulted by Kirby Baker after she leads him on.
  Fact 0.133: Myrna Wong destroys Kirby Baker and his office in retaliation.
  Fact 0.134: Myrna Wong has Kirby Baker sent to jail for assault.
  Fact 0.135: Tobias Anderson plays 'Cranky' Barney Crunk.
  Fact 0.136: Barney Crunk is the town's nosy mailman.
  Fact 0.137: Barney Crunk had the bad habit of peeking in everyone's mail.
  Fact 0.138: Barney Crunk is caught in flagrante delicto on film with Willamae Jones.
  Fact 0.139: Royce D. Applegate plays Dutch.
  Fact 0.140: Dutch is one of two kidnappers who abduct Skeeter Duggan at Flora Simpson-Reilly's orders.
  Fact 0.141: J.J. Barry plays Tex.
  Fact 0.142: Tex is the mastermind of the kidnap plot to get Skeeter Duggan out of the way.
  Fact 0.143: The kidnap plot lets Flora Simpson-Reilly and her friends commit election fraud.
  Fact 0.144: Tex is arrested.
  Fact 0.145: Dutch is arrested.
  Fact 0.146: Tex and Dutch rat out Flora and her friends on their scheme.
  Fact 0.147: Pitt Herbert plays Henry Reilly.
  Fact 0.148: Henry Reilly is Flora's overly dominated husband.
  Fact 0.149: Henry Reilly is the grandfather of Edwina and Bettina.
  Fact 0.150: Henry Reilly is wealthy.
  Fact 0.151: Henry Reilly is very weak-willed.
  Fact 0.152: Henry Reilly is known for acquiescing to his wife's schemes.
  Fact 0.153: Arlen Stuart plays Bertha Harper.
  Fact 0.154: Bertha Harper is the wife of Otis Harper.
  Fact 0.155: Bertha Harper gets annoyed by her husband's continual drinking.
  Fact 0.156: Bertha Harper is terrified when her house is destroyed by pink-painted elephants.

Retrieved items:
<item 1>
Harper Valley PTA (film)
Olive Glover , the PTA 's Recording Secretary who has a hardcore gambling addiction , has stolen money from the Milk Fund Rally , one of the PTA 's numerous
fund raisers , and intends to having Mavis framed for the crime and arrested . Leaving Dee to stall the PTA Board meeting , Stella and Alice follow Olive to a
racing stable and recover the stolen money , some of which had been marked by Will . As Stella and Alice race back to town , Will and Herbie spot the kidnappers
and Skeeter outside the abbey from a helicopter and notify the girls . Disguised as nuns , Stella and Alice find Skeeter , free him and manage to escape with
him after a wild car chase ending with the kidnappers crashing into a stream . Ultimately , Flora 's scheme to prevent Stella 's nomination fails miserably :
Olive , who would have been the swing vote against Stella , is arrested for embezzlement just as the PTA Board is about to vote against Stella 's candidacy .
</item 1>

<item 2>
Harper Valley PTA (film)
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 2>

<item 3>
Harper Valley PTA (film)
Dutch and Tex , already in custody for the Skeeter Duggan kidnapping , tell the police that Flora was behind it all to keep Stella off the PTA Board . Stella
decisively wins the election and becomes the new PTA president , with the whole town voting to get rid of Flora and her snobbish friends . Will and Stella then
fly off in his helicopter ( which is trailing a sign saying `` Stella Johnson for Mayor '' ) to get married . Cast and characters ( edit ) Barbara Eden as
Stella Johnson , a widowed cosmetics salesperson with a young daughter , whose joie de vivre , her principles , and her individuality anger most of the powerful
people in town and on the Parent Teachers Association board . She inevitably becomes PTA president after embarrassing Flora , the snobby former President and
her equally snobby friends . Ronny Cox as Willis `` Will '' Newton , a wealthy member of the PTA who does n't agree with Flora and her snobby allies and is in
love with Stella . He and Stella get married at the end of the movie .
</item 3>

<item 4>
Harper Valley PTA (film)
Simpson - Reilly at one of her grand social gatherings , 3 ) exposing the secret antics of a supposedly prim - and - proper female board member / teacher , and
4 ) sending a herd of pink - painted elephants into the bedroom of a alcoholic board member . During the course of the movie , she finds out that one of the
male PTA members , wealthy Willis Newton ( who was not a party to the PTA letter ) , has fallen in love with her . Will and another male on the PTA board ,
Skeeter Duggan , the town 's Notary public , are sympathetic to Stella and do not agree with Flora and her cronies . After being informed by Will of the current
PTA Board 's incompetence and mismanagement and with his help , Stella is convinced to make a run for President of the PTA , a move which infuriates Flora and
her allies . After a makeover , which sees her braces removed and her hair styled , Dee also finds a boyfriend in handsome Carlyle , a popular school track star
, which incurs the jealousy of Bettina Reilly , the equally snobbish granddaughter of Flora .
</item 4>

<item 5>
Harper Valley PTA (film)
Fay DeWitt as Willamae Jones , a snide biology teacher at the junior high school who is also a member of the PTA . She makes no secret of the fact that she
favors the Reilly twins , due to the connections between her and Flora . Notorious for being a nymphomaniac ( though she hides it under a prim - and - proper
façade ) , she is caught in flagrante delicto with Barney Crunk , the town 's mailman , on film . DeVera Marcus as Holly Taylor , Bobby 's obviously overbearing
wife , who tends to drink a lot when Bobby is out of town , and does n't approve of Bobby 's lusting , or of anything else he does ( this is different from the
character in the song , who `` seems to use a lot of ice whenever ( her husband ) 's away '' , implying adultery with the iceman ) . However , despite her ties
to Flora and her scheming friends , she , like Shirley Thompson , is spared any retribution from Stella , due to Stella refusing to date Bobby .
</item 5>

<item 6>
Harper Valley PTA (film)
He had a stampede of elephants , painted pink , stormed through his house , destroying it . Amzie Strickland as Shirley Thompson , a member of the PTA board who
tends to drink a lot of gin . Though she is allied with Flora and her friends , she is one of four PTA members ( Will , Skeeter and Holly Taylor are the others
) who are spared any retribution from Stella . She was seen as the most sympathetic of the board , as she tended to be more manipulated as opposed to being
manipulative . It was never revealed whether or not she retained her seat on the PTA , but it is presumed that she became more sympathetic towards Stella as she
was seen waving goodbye at Olive as she was being arrested . Bob Hastings as Skeeter Duggan , a member of the PTA board , and the town 's Notary public who is
sympathetic to Stella . He is kidnapped by Dutch and Tex at Flora Simpson Reilly 's orders . Audrey Christie as Flora Simpson - Reilly , The movie 's main
antagonist .
</item 6>

<item 7>
Harper Valley PTA (film)
Harper Valley PTA ( film ) - wikipedia Harper Valley PTA ( film ) Jump to : navigation , search Harper Valley PTA Theatrical release poster Directed by Richard
Bennett Produced by George Edwards Written by George Edwards Barry Schneider Starring Barbara Eden Nanette Fabray Ronny Cox Louis Nye Susan Swift Pat Paulsen
Music by Nelson Riddle Cinematography Willy Kurant Edited by Michael Economou Distributed by April Fools Productions Release date May 23 , 1978 ( 1978 - 05 - 23
) ( Midwest ) June 2 , 1978 ( 1978 - 06 - 02 ) ( Canada ) August 2 , 1978 ( 1978 - 08 - 02 ) ( Los Angeles ) January 12 , 1979 ( 1979 - 01 - 12 ) ( New York
City ) Running time 93 minutes Country United States Language English Budget $1 million Box office $25 million ( USA ) Harper Valley PTA is a 1978 American
comedy film inspired by the popular 1968 country song `` Harper Valley PTA '' written by Tom T. Hall and performed by country singer Jeannie C. Riley .
</item 7>

<item 8>
Harper Valley PTA (film)
The film grossed over $2 million its opening weekend , $5.8 million in its first three weeks and over $16 million after twelve weeks . The film opened in Los
Angeles on August 2 , 1978 and in New York City on January 12 , 1979 . Soundtrack ( edit ) Harper Valley PTA : Original Soundtrack Recording Soundtrack album by
various artists Released June 1978 Recorded Singleton Sound Studios Nashville , Tennessee Genre Soundtrack Length 29 : 50 Label Plantation Records Producer
Shelby S. Singleton , Jr . Singles from Harper Valley PTA `` Harper Valley PTA ( re-issue ) '' Released : July 1978 In June 1978 , a soundtrack album was
released on vinyl , cassette and 8 - track tape by Plantation Records . To promote the film 's release and its soundtrack , the title song by Jeannie C. Riley
was re-issued as a single . The album made its compact disc premiere through Varèse Sarabande on October 27 , 2017 .
</item 8>

<item 9>
Harper Valley PTA (film)
He was arrested for indecent exposure after being set up by Stella . Ron Masak as Herbie Maddox , the head bartender at Kelly 's bar , and Stella 's ally
against Flora and her friends . He has a crush on Stella , and is one of her friends . Clint Howard as Corley , a young delivery person , who works for the
local florist shop , who brings Stella flowers from Will . Susan Swift as Dee Johnson , Stella 's 14 - year - old daughter , who is threatened with expulsion
from school if her mother does n't conform to the way the PTA wants her to behave . She has a hand in assisting her mother and Alice with one of their revenge
schemes . She loses her braces , gets a makeover , and ends up with a boyfriend , Carlyle . Pat Paulsen as Otis Harper , the descendant of the founding family
of Harper Valley . A PTA member who is allied with Flora and her friends . Has a tendency to drink all the time , which annoys his wife , Bertha . He had a
stampede of elephants , painted pink , stormed through his house , destroying it .
</item 9>

<item 10>
Harper Valley PTA (film)
The letter denounces her for her not following the societal mores of the day and the community and further stating that if she does not change her ways more to
the board 's liking , Dee will be punished for her mother 's `` sins '' by being expelled from school . Infuriated by the board 's supposed superiority and
their glaring hypocrisy , Stella storms to the PTA meeting being held that day , and proceeds to tell most of the PTA members off by exposing their hidden
skeletons for the town to see . After her house is TP'ed ( Toilet - Papered ) and a rock with a vile note attached is thrown through her window in retaliation ,
Stella prepares to get even with those who would want her driven out of town . She teams up with her friends , beautician Alice Finley and bartender Herbie
Maddox , and ( along with Dee 's help ) wreaks hilarious and justified revenge on six of the hypocritical PTA members , with methods including : 1 ) tricking a
married male board member who has repeatedly tried to date Stella into a disastrous rendezvous , 2 ) embarrassing Mrs.
</item 10>

<item 11>
Harper Valley PTA (film)
Side 1 `` Harper Valley PTA '' -- performed by Jeannie C. Riley `` Dee 's Visit '' ( instrumental ) -- performed by Nelson Riddle `` Mr. Harper '' -- performed
by Barbara Eden `` Alice 's Place '' ( instrumental ) -- performed by Nelson Riddle `` High School Confidential '' -- performed by Jerry Lee Lewis `` Willie Mae
'' ( instrumental ) -- performed by Nelson Riddle Side 2 `` Harper Valley PTA '' ( instrumental ) -- performed by Nelson Riddle `` Widow Jones '' -- performed
by Barbara Eden `` Twin Tune '' ( instrumental ) -- performed by Nelson Riddle `` Ballad of a Teenage Queen '' -- performed by Johnny Cash `` Ice Cream Disco ''
( instrumental ) -- performed by Nelson Riddle `` Whatever Happened to Charlie Brown '' -- performed by Rita Remington & Carol Channing `` Ending ( Reprise :
Harper Valley PTA ) '' ( instrumental ) -- performed by Nelson Riddle Television series ( edit ) Main article : Harper Valley PTA ( TV series ) In 1981 , Harper
Valley PTA was made into a television sitcom ( created by Sherwood Schwartz ) which aired on NBC from January 1981 to May 1982 .
</item 11>

<item 12>
Harper Valley PTA (film)
Audrey Christie as Flora Simpson - Reilly , The movie 's main antagonist . She is the pompous and extremely snobbish president of the PTA board who thoroughly
despises Stella ( who defeats her for president at the end of the movie ) and all she stands for . So desperate is she to retain her power and prestige in the
community that she has a fellow member of the PTA ( Skeeter Duggan ) kidnapped so she and her allies can commit election fraud . She is embarrassed when her
permanent set is destroyed by a hair depilatory at the beauty salon . Molly Dodd as Olive Glover , the recording secretary of the PTA who is a gambling addict .
Clearly the most corrupt and most vindictive member of the PTA board , she is eventually arrested for embezzlement after having a load of hay and horse manure
dumped on top of her . She is the one who initially angers Stella by sending her the letter denouncing her , and tries to get Dee 's friend , Mavis , arrested
for embezzlement .
</item 12>

<item 13>
Harper Valley PTA (film)
Barbara Eden reprised her role as Stella Johnson for the series which lasted two seasons and a total of 30 episodes were produced . References ( edit ) Jump up
^ St. Petersburg Times Jump up ^ Milwaukee Sentinel : Elephant injures Nanette Fabray Jump up ^ Observer Reporter External links ( edit ) Harper Valley PTA on
IMDb Harper Valley PTA at the TCM Movie Database Harper Valley PTA at AllMovie Harper Valley PTA at the American Film Institute Catalog Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Harper_Valley_PTA_(film)&oldid=818590841 '' Categories : 1978 films English - language films 1970s comedy films
American comedy films American films American independent films Feminist films Films about revenge Films adapted into television programs Films based on songs
Films set in Ohio Films shot in Ohio Films shot in Los Angeles 1978 soundtracks Film soundtracks Hidden categories : Articles with hAudio microformats Album
infoboxes lacking a cover Music infoboxes with deprecated parameters Talk Contents About Wikipedia Add links This page was last edited on 4 January 2018 , at 12
: 58 .
</item 13>

<item 14>
Slasher (TV series)
Mark Ghanimé as Justin Faysal , who with husband Robin purchased several properties in Waterbury , including the storefront location that serves as Sarah 's art
gallery . Dylan Taylor as Bryan Ingram , Sarah 's father Alysa King as Rachel Ingram , Sarah 's mother Victoria Snow as Sonja Edwards , Brenda 's former
childhood friend and her intended victim in a prom night 1968 incident . Hannah Endicott - Douglas as Ariel Peterson , Heather 's missing daughter Shawn Ahmed
as Sharma , an officer in Waterbury 's police force Booth Savage as Ronald Edwards , the Mayor of Waterbury Susannah Hoffman as Marjorie Travers , a prostitute
and drug addict Season 2 : Guilty Party ( edit ) Leslie Hope as Judith Berry Lovell Adams - Gray as Peter Broome Jim Watson as Noah Jenkins Christopher Jacot as
Antoine Paulino Nunes as Mark Rankin Ty Olsson as Glenn Morgan / Benny Ironside : A former prisoner , and the sixth to die in the present . A year ago , Benny
was serving time in prison when he met a new inmate with whom he entered into a romantic relationship .
</item 14>

<item 15>
Harper Valley PTA (film)
The film starred Barbara Eden , Nanette Fabray , Ronny Cox , Louis Nye and Susan Swift , directed by Richard Bennett , and was mainly released to drive - in
theaters throughout the summer of 1978 . The film has a cult following in fans of the original song . The film 's promotional tagline is : `` The song was
scandalous . The movie is hilarious ! '' Contents ( hide ) 1 Plot 2 Cast and characters 3 Production and release 3.1 Filming 3.2 Release 4 Soundtrack 5
Television series 6 References 7 External links Plot ( edit ) Stella Johnson is a beautiful widowed single mother who lives in the town of Harper Valley , Ohio
. She sells cosmetics door - to - door for the fictitious AngelGlo Cosmetics and is not afraid to enjoy life . Her fourteen - year - old daughter , Dee , is a
student at Harper Valley Junior High School . After leaving school , Dee brings her mother a letter from the school 's Parent Teacher Association board , which
is led by the pompous and snobbish Flora Simpson - Reilly .
</item 15>

<item 16>
Harper Valley PTA (film)
He is caught in flagrante delicto on film with Willamae Jones . Royce D. Applegate as Dutch , one of two kidnappers who abduct Skeeter Duggan at Flora Simpson -
Reilly 's orders . J.J. Barry as Tex , the mastermind of the kidnap plot to get Skeeter Duggan out of the way so Flora Simpson - Reilly and her friends could
commit election fraud . He and his accomplice Dutch are arrested and the two of them rat out Flora and her friends on their scheme . Pitt Herbert as Henry
Reilly , Flora 's overly dominated husband and grandfather to Edwina and Bettina . Henry is wealthy , but is very weak - willed and is known for acquiescing to
his wife 's schemes . Arlen Stuart as Bertha Harper , wife of Otis Harper , who gets annoyed by her husband 's continual drinking . She is terrified when her
house is destroyed by pink - painted elephants .
</item 16>

<item 17>
Harper Valley PTA (film)
She is terrified when her house is destroyed by pink - painted elephants . Production and release ( edit ) Filming ( edit ) Harper Valley PTA was filmed in
twenty - seven days from October 3 , 1977 to December 8 , 1977 . It was filmed on location for one week in the town of Lebanon , Ohio and then continued in Los
Angeles , California . The track meet scene was filmed at Simi Valley High School On October 31 , 1977 , production ceased temporarily when Nanette Fabray was
knocked to the ground by a spooked elephant while shooting a scene involving pink elephants in the Hancock Park neighborhood of Los Angeles , California ; she
suffered a severe concussion , bruises and back sprains and was taken to Cedars - Sinai Medical Center where her condition was reported as serious but stable .
Following her recovery , filming resumed on November 30 . Release ( edit ) Harper Valley PTA opened in six theaters in Lebanon , Cincinnati and Dayton , Ohio on
May 23 , 1978 in accordance with executive producer Phil Borack 's plan to release the film first in smaller markets , where regional success could encourage
exhibitors in bigger cities to book the film .
</item 17>

<item 18>
Harper Valley PTA (film)
Also shown are Edwina , Bettina 's identical twin sister who is just as snobbish as Bettina , and Dee 's best friend Mavis . Real estate agent Kirby Baker , a
member of the PTA Board , plans to ruin Stella by foreclosing on her house ( which his company owns ) , but is arrested for assaulting Myrna Wong , an Asian -
American martial arts expert helping Stella to set up the lecherous Baker . Now things become more and more desperate . The board finally decide to resort to
criminal means to maintain the power they hold , which is fast slipping away thanks to Stella 's growing popularity . The board members then decide to hire a
couple of kidnappers named Dutch and Tex to have Skeeter abducted so they can commit election fraud . The kidnappers snatch Skeeter as he is taking the trash
out and take him in a nearby abbey , where he is imprisoned and made drunk on wine .
</item 18>

<item 19>
Harper Valley PTA (film)
He and Stella get married at the end of the movie . Nanette Fabray as Alice Finley , Stella 's best friend and co-conspirator against the snobs of Harper Valley
. She owns and operates the La Moderne Beauty Shop . Louis Nye as Kirby Baker , a local real estate agent who is allied with Flora and her friends . Notorious
for being a lecherous playboy and infamous for impregnating his secretaries , one of whom , Gladys Wilmot , left town to see an abortionist in Cincinnati . As
part of a plan to discredit Stella , he tries to foreclose on Stella 's house , which infuriates her . He then gets arrested and jailed for attacking Myrna Wong
, a friend of Stella 's , who rebuffs his advances , throwing him by use of martial arts and destroying the office . John Fiedler as Bobby Taylor , a man on the
PTA who lusts after Stella . Overly dominated by his wife , Holly . Although open to allow Stella to speak , he is not above having a fellow PTA board member
kidnapped to commit election fraud .
</item 19>

<item 20>
Harper Valley PTA (film)
Louise Foley as Mavis , Dee Johnson 's best friend , who is nearly framed for a crime she did not commit by the vindictive Olive Glover . Brian Cook as Carlyle
, a popular track star who chooses Dee , after she gets a makeover , and angers Bettina Reilly in the process . Laura Teige as Bettina Reilly , One of Flora 's
twin granddaughters , who wants to be with Carlyle , and is jealous when he chooses Dee over her . She tends to be as snotty as her grandmother . Jan Teige as
Edwina Reilly , Bettina 's twin sister , who is just as snotty as her . Irene Yah - Ling Sun as Myrna Wong , a friend of Stella 's who is a judo expert ; she is
assaulted by Kirby Baker ( after leading him on ; she destroys him and his office in retaliation ) and has him sent to jail for assault . Tobias Anderson as ``
Cranky '' Barney Crunk , the town 's nosy mailman who had the bad habit of peeking in everyone 's mail .
</item 20>
=== END ITEM id=69a4a2df6bc04379 ===

=== ITEM id=c602830a6cc5b154 ===
Gold sentences and facts:
Sentence 0: George Albert Smith Sr. (April 4, 1870 – April 4, 1951) was an American religious leader who served as the eighth president of The Church of Jesus Christ of Latter-day Saints (LDS Church).
  Fact 0.0: George Albert Smith Sr. was born on April 4, 1870.
  Fact 0.1: George Albert Smith Sr. died on April 4, 1951.
  Fact 0.2: George Albert Smith Sr. was an American religious leader.
  Fact 0.3: George Albert Smith Sr. served as the eighth president of The Church of Jesus Christ of Latter-day Saints (LDS Church).
Sentence 1: Wong Jing ( born 3 May 1955) is a Hong Kong film director, producer, actor, presenter, and screenwriter.
  Fact 1.0: Wong Jing was born on 3 May 1955.
  Fact 1.1: Wong Jing is a Hong Kong film director.
  Fact 1.2: Wong Jing is a Hong Kong film producer.
  Fact 1.3: Wong Jing is a Hong Kong actor.
  Fact 1.4: Wong Jing is a Hong Kong presenter.
  Fact 1.5: Wong Jing is a Hong Kong screenwriter.

Retrieved items:
<item 1>
The Padlock
The role of Mungo was, again, played by a white actor.

 Opera Theatre of Chicago have recently revived the piece (2007?)

 where, it would seem, the role of Mungo was changed to that of an Irish servant.
</item 1>

<item 2>
Feng Xingxi
Feng Xingxi (馮行襲) (died July 31, 910), courtesy name Zhengchen (正臣), formally Prince Zhongjing of Changle (長樂忠敬王), was a warlord late in the Chinese dynasty
Tang Dynasty who later became a subject of the succeeding Later Liang.

 He was tall and strong and known as "Green Face Feng" for his green birthmark on his face.
</item 2>

<item 3>
Angelino Apelar
Angelino "Andy" Baldemor Apelar (June 16, 1927 - January 23, 2006) was an Evangelical Christian leader in the Filipino American community, and a founder of the
Association of Filipino Churches (AFC) of the Christian and Missionary Alliance.

 He had served as a missionary/pastor and radio broadcaster in the Philippines before moving to the United States to start the AFC.

 He served as president for several terms.

 He graduated from the Far Eastern Bible Institute and Seminary, where he also met his future wife, Purita Palomar, a member of one of Capiz province's
influential families.

 They have two children: Faith and Jemuel Apelar.
</item 3>

<item 4>
D. Arthur Haycock
David Arthur Haycock (September 4, 1916 – February 25, 1994) was a personal secretary to several twentieth-century presidents of The Church of Jesus Christ of
Latter-day Saints (LDS Church), including George Albert Smith, Joseph Fielding Smith, Harold B. Lee, Spencer W. Kimball and Ezra Taft Benson.
</item 4>

<item 5>
Old Church of St George, Hill Street Dublin
The Old Church of St. George, commonly called "Little George's" in Hill Street (formerly Temple Street Lower) Parish of St. Mary, Dublin was built in 1668 by
the Eccles family for their workmen and also as a chapel-of-ease to the nearby St. Mary's Church.

 However, that St. Mary's Church was not St. Mary's Church, Dublin as its foundation stone was laid in 1700, and it was not St. Mary's Abbey, Dublin as it was
dissolved in 1539.

 Therefore St George's church, Hill Street, may have been a Chapel-of-Ease to St. Michan's Church in Church Street.

 The main body of the church, with the exception of the tower, was demolished in 1894.
</item 5>

<item 6>
The Chinese Agent
The Chinese Agent (1970) is a comic novel by Michael Moorcock.

 It is a revision of "Somewhere in the Night", which Moorcock published in 1966 under the pseudonym Bill Barclay.

 Although Moorcock is best known as the author of fantasy fiction and science fiction-based parables such as "Behold the Man" and "The Dancers at the End of
Time", here he writes a light-hearted caper that parodies the spy novel genre.
</item 6>

<item 7>
The Conman
The Conman is a 1998 Hong Kong action comedy film directed by Wong Jing and starring Andy Lau, Athena Chu and Nick Cheung.

 Despite the Chinese title, which translates as "Knight of Gamblers 1999", Andy Lau does not reprise his role as the "Knight of Gamblers" from the "God of
Gamblers" series, which was also directed by Wong Jing.

 The film was followed by a sequel "The Conmen in Vegas", which Lau and Cheung return with new cast members Natalis Chan, Kelly Lin, Meggie Yu and Alex Man.
</item 7>

<item 8>
Adam Fox
Adam Fox (1883 – 1977), Canon, was the Dean of Divinity at Magdalen College, Oxford.

 He was one of the first members of the "Inklings", a literary group which also included C.S. Lewis and J.R.R. Tolkien.

 Between 1938 and 1942 he was Professor of Poetry.

 Later he became Canon of Westminster Abbey and he is buried there in Poet's Corner.

 He was also Warden (Headmaster) of the famous Radley College.
</item 8>

<item 9>
Chao-Li Chi
Chao-Li Chi (; April 5, 1927 – October 16, 2010) was a Shanxi-born actor and dancer who worked extensively in American television, including his best known role
as Chao-Li, the faithful majordomo and chauffeur of Jane Wyman's character in "Falcon Crest".

 Additionally, his film credits include "Big Trouble in Little China", "The Joy Luck Club", "The Nutty Professor", "Wedding Crashers" and "The Prestige".

 He was featured in the short film by Maya Deren, "Meditation on Violence", in 1948.
</item 9>

<item 10>
George A. Smith
George Albert Smith (June 26, 1817 – September 1, 1875) (known throughout his life as George A. Smith) was an early leader in the Latter-day Saint movement.

 He served in the Quorum of the Twelve Apostles and as a member of the First Presidency of The Church of Jesus Christ of Latter-day Saints (LDS Church).
</item 10>

<item 11>
Albert Smith Medal
The Albert Smith Memorial Medal is the award given to the Man of the Match in the final of the Camanachd Cup, the blue riband trophy of the sport of shinty.

 It has been presented every year since 1972 by the Smith family of Fort William in honour of Albert Smith Sr. (Born in 1888, Lochuanagan, Fort Augustus.)

 The widow of his only son, Albert Smith Jr. currently presents the medal.

 Albert Sr.'s grandson, Victor Smith is a former player for Fort William Shinty Club but never won the medal despite featuring as a key player in several Fort
William wins.
</item 11>

<item 12>
Ba-Jia-Jiang
These actions evolved into Taiwanese folk activities, which are part of the Wu Array (Military Array, 武陣) in Din Tao (Taiwanese troupes, 陣頭).

 Ba Jia Jiang is responsible for the capture of ghosts and evil spirits, bringing safety and good luck, and providing protection.

 They contain a strong religious nature, and Din Tao (Taiwanese troupes, 陣頭) often seem as mysterious, threatening and serious.

 Some Ba Jia Jiang members have relations with Taiwanese gangsters.
</item 12>

<item 13>
Ba-Jia-Jiang
Ba Jia Jiang (八家將) originated from the Chinese folk beliefs and myths, and usually generally refers to eight members of the godly realm.

 The general understanding of the origin of Ba Jia Jiang is that it is derived from the existence of eight generals who performed exorcism of evil spirits for
the Wufu Emperor (五福大帝).

 These eight generals became revered as the gods of the underworld, and are represented as the bodyguards or attendants for the temples of the nether Gods such
as the Dongyue Emperor (東獄大帝), Yama (King of Hell, 閻羅王) and Cheng Huang (the City Gods, 城隍).

 Gradually Ba Jia Jiang evolved to appear also as bodyguards to Wang Ye (Royal Lord, 王爺) and Matsu (媽祖), and at many other temples.

 Later on, believers at those temples dressed up as Ba Jia Jiang in order to defend the Gods.
</item 13>

<item 14>
George Albert Smith
George Albert Smith Sr. (April 4, 1870 – April 4, 1951) was an American religious leader who served as the eighth president of The Church of Jesus Christ of
Latter-day Saints (LDS Church).
</item 14>

<item 15>
Wong Jing
Wong Jing ( born 3 May 1955) is a Hong Kong film director, producer, actor, presenter, and screenwriter.

 A prolific filmmaker with strong instincts for crowd-pleasing and publicity, Wong Jin has played a prominent role in the Hong Kong cinema of the last
quarter-century.
</item 15>

<item 16>
Justin Smith (milliner)
Justin Smith (born 1978) is a leading British milliner based in London.

 He creates bespoke millinery under the J Smith Esquire brand for a portfolio of private clients that includes Angelina Jolie, Brad Pitt and Amal Clooney.

 Smith's hats have been exhibited around the world, and have been acquired by such museums as the Fashion Institute of Technology in New York and the Victoria &
Albert Museum in London for Hats: An Anthology curated by Stephen Jones.

 His work is in continuous demand by stylists and photographers for the quality style press.

 He has been visiting lecturer at London's Royal College of Art and has conducted seminars and teaching workshops for the British Council.
</item 16>

<item 17>
Smith Fieldhouse
The George Albert Smith Fieldhouse is a 5,000 seat multi-purpose arena in Provo, Utah.

 Built in 1951, it is the home of the Brigham Young University Cougars volleyball teams and most home gymnastics meets.

 It was named for George Albert Smith, the eighth president of The Church of Jesus Christ of Latter-day Saints, who died the year the fieldhouse opened.

 Prior to the Marriott Center opening in 1971 it was home to the basketball teams.

 At that time, the arena held 10,500 people.

 Smith Fieldhouse also has a track and several offices used by BYU's athletic department.
</item 17>

<item 18>
Joey Bishop
Joseph Abraham Gottlieb (February 3, 1918 – October 17, 2007), known professionally as Joey Bishop, was an American entertainer who appeared on television as
early as 1948 and eventually starred in his own weekly comedy series playing a talk show host, then later hosted a late night talk show.

 He later became a member of the "Rat Pack" with Frank Sinatra, Peter Lawford, Sammy Davis, Jr., and Dean Martin.
</item 18>

<item 19>
Ellis Gowing
Gowing was educated at Fort Street High School and the University of Sydney; and ordained in 1907.

 He began his career as a Curate at The Oaks, New South Wales, after which he served at Armidale Cathedral.

 Coming to England he was on the staff of St James the Less, Bethnal Green then domestic chaplain to the Bishop of Chelmsford from 1914 to 1917.

 He was vicar of Prittlewell from 1917 until his death; an honorary canon of Chelmsford Cathedral from 1921 to 1938 and Rural Dean of Canewdon from 1918 to
1938.

 He was given the Freedom of the County Borough of Southend-on-Sea in 1953.
</item 19>

<item 20>
Mario Gaoa
Mario Gaoa (born 1971) is a New Zealand actor, writer and director, best known as a member of the Naked Samoans comedy group.

 He is of Samoan descent.

 As part of the group he has appeared in the film Sione's Wedding; provided the voices of Sione Tapili and God in the animated series Bro'Town, which he also
co-writes; and acted in various Naked Samoans comedic theatre performances.

 He has also appeared in the film Nightmare Man and briefly in the television series .
</item 20>
=== END ITEM id=c602830a6cc5b154 ===
