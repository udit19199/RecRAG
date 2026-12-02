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

=== ITEM id=9ee024adc8245cb5 ===
Gold sentences and facts:
Sentence 0: Network officials , concerned for the show 's future , turned to Tim Russert , the network 's Washington , D.C. , bureau chief . He took over as moderator of Meet the Press on December 8 , 1991 , and remained with the program until his death on June 13 , 2008 , becoming the longest serving moderator in the program 's history .
  Fact 0.0: Network officials were concerned for the show's future.
  Fact 0.1: Network officials turned to Tim Russert.
  Fact 0.2: Tim Russert was the network's Washington, D.C., bureau chief.
  Fact 0.3: Tim Russert took over as moderator of Meet the Press on December 8, 1991.
  Fact 0.4: Tim Russert remained with Meet the Press until his death on June 13, 2008.
  Fact 0.5: Tim Russert became the longest serving moderator in the history of Meet the Press.
Sentence 1: Martha Rountree 1947 -- 1953 Ned Brooks 1953 -- 1965 Lawrence E. Spivak 1966 -- 1975 Bill Monroe 1975 -- 1984 Roger Mudd and Marvin Kalb ( co-moderators ) 1984 -- 1985 Marvin Kalb 1985 -- 1987 Chris Wallace 1987 -- 1988 Garrick Utley 1989 -- 1991 Tim Russert 1991 -- 2008 Tom Brokaw 2008 David Gregory 2008 -- 2014 Chuck Todd 2014 -- present
  Fact 1.0: Martha Rountree was moderator from 1947 to 1953.
  Fact 1.1: Ned Brooks was moderator from 1953 to 1965.
  Fact 1.2: Lawrence E. Spivak was moderator from 1966 to 1975.
  Fact 1.3: Bill Monroe was moderator from 1975 to 1984.
  Fact 1.4: Roger Mudd and Marvin Kalb were co-moderators from 1984 to 1985.
  Fact 1.5: Marvin Kalb was moderator from 1985 to 1987.
  Fact 1.6: Chris Wallace was moderator from 1987 to 1988.
  Fact 1.7: Garrick Utley was moderator from 1989 to 1991.
  Fact 1.8: Tim Russert was moderator from 1991 to 2008.
  Fact 1.9: Tom Brokaw was moderator in 2008.
  Fact 1.10: David Gregory was moderator from 2008 to 2014.
  Fact 1.11: Chuck Todd has been moderator since 2014.

Retrieved items:
<item 1>
*Meet the Press*, created by Martha Rountree, began on radio in 1945 and on NBC television on November 6, 1947, becoming television’s longest-running program.
The Washington-based Sunday public-affairs show features extended interviews and often panels; it expanded to an hour in 1992. Tim Russert moderated from 1991
until his 2008 death, achieving strong ratings. Chuck Todd succeeded David Gregory in 2014 and launched *MTP Daily* in
</item 1>

<item 2>
Meet the Press
This section , in the next two paragraphs , needs additional citations for verification . Please help improve this article by adding citations to reliable
sources . Unsourced material may be challenged and removed . ( September 2014 ) ( Learn how and when to remove this template message ) Meet the Press was
originally presented as a 30 - minute press conference with a single guest and a panel of questioners . Its first guest was James Farley , who served as
Postmaster General , Democratic National Committee chairman and campaign manager to Franklin Delano Roosevelt under the first two terms of the New Deal
Administration . Creator Rountree served as its first host , the program 's only female moderator to date . She stepped down on November 1 , 1953 , and was
succeeded by Ned Brooks , who remained as moderator until his retirement on December 26 , 1965 . Spivak became the moderator on January 1 , 1966 , moving up
from his role as a permanent panelist . He retired on November 9 , 1975 , on a special one - hour edition that featured , for the first time , a sitting
president , Gerald Ford , as guest .
</item 2>

<item 3>
Meet the Press
The next week , Bill Monroe , previously a weekly panelist like Spivak had been years before , took over as moderator and stayed until June 2 , 1984 . For the
next seven and a half years , the program then went through a series of hosts as it struggled in the ratings against ABC 's This Week with David Brinkley .
Roger Mudd and Marvin Kalb , as co-moderators , followed Monroe for a year , followed by Chris Wallace ( who would later to go on to a much longer run as host
of the rival program Fox News Sunday ) from 1987 to 1988 . Garrick Utley , then hosting Weekend Today , concurrently hosted Meet the Press from 1989 through
December 1 , 1991 . All this occurred despite the increasing ratings of NBC News ' other programs ( and those of the network generally ) during that period .
The program originally aired at noon Eastern Time every Sunday , before moving to a 9 : 00 a.m. slot by the early 1990s . Under Russert ( edit ) Meet the Press
logo used from September 10 , 1995 to June 2008 .
</item 3>

<item 4>
Meet the Press
It originates from NBC 's bureau in Washington , D.C. The longevity of Meet the Press can be illustrated in consideration of the fact that the program debuted
during what was only the second official `` network television season '' for American television . One historical landmark of the program is that it was the
first on which a sitting U.S. President , Gerald Ford , appeared on a live television network news program , which occurred on the November 9 , 1975 broadcast .
The program has been hosted by 12 different moderators to date , beginning with creator Martha Rountree . The show 's moderator since 2014 is Chuck Todd , who
also serves as political director for NBC News . Currently , the hour - long program airs in most markets on Sundays at 9 : 00 a.m. live in the Eastern Time
Zone and on tape delay elsewhere . Meet the Press is also occasionally pre-empted due to network coverage of sports events held outside of the U.S. The program
is also rebroadcast on Sundays at 2 : 00 p.m. , and Mondays at 2 : 00 a.m. and sometimes 4 : 00 a.m.
</item 4>

<item 5>
Meet the Press began as a 30-minute Sunday press conference with one guest and a panel. James Farley was its first guest; creator Martha Rountree was its first
and only female moderator, followed by Ned Brooks, Lawrence Spivak, and Bill Monroe. Later co-hosts included Roger Mudd, Marvin Kalb, Chris Wallace, and Garrick
Utley, during a ratings struggle against This Week. Notable moments included Whittaker Chambers’s 1948 accusation against Alger H
</item 5>

<item 6>
Meet the Press
Meet the Press - Wikipedia Meet the Press Jump to : navigation , search This article is about the American public affairs program . For the Australian program ,
see Meet the Press ( Australian TV program ) . Meet the Press Genre Public affairs / news analysis program Created by Martha Rountree Lawrence E. Spivak
Directed by Rob Melick Presented by Chuck Todd ( for past moderators , see section ) Narrated by Fred Facey Bert Pence Dennis Haysbert Theme music composer John
Williams Opening theme `` The Pulse of Events '' ( fourth part of The Mission ) Country of origin United States Original language ( s ) English No. of seasons
70 No. of episodes 3,600 + ( weekly ) ( as of 2017 ) Production Executive producer ( s ) John Reiss Location ( s ) NBC News Washington Bureau , Washington ,
D.C.
</item 6>

<item 7>
Meet the Press
NBC management became uncertain as to the future direction of the program . A new set was introduced on May 2 , 2010 , featuring video screens and library -
style bookshelves ; David Gregory would preview the guests to be featured during each week 's broadcast using a large video screen . Different , modified intro
music was also introduced , with the Meet the Press theme music in a shorter `` modernized ( style ) ... the beginning repeated with drum beats '' ( see `` High
- definition broadcasting '' below for additional information ) . Transition to Todd ( edit ) U.S. President Barack Obama participates in an interview with Todd
in the Cabinet Room of the White House ; September 6 , 2014 . In response to declining viewership , rumors surfaced in August 2014 that Gregory would be
replaced as the program 's moderator . NBC News President Deborah Turness apparently had held discussions with Jon Stewart ( host of Comedy Central 's satirical
news program The Daily Show ) to replace Gregory , which Stewart later confirmed in a Rolling Stone interview , saying , `` My guess is they were casting as
wide and as weird a net as they could .
</item 7>

<item 8>
Chuck Todd became Meet the Press moderator on September 7, 2014, succeeding David Gregory, and launched MSNBC’s Meet the Press Daily on September 28, 2015. The
show’s set supported experimental HD broadcasts in the 1990s, but NBC continued airing it in standard definition until May 2, 2010, when it became the network’s
last NBC News program to switch to HD. Moderators have included Martha Rountree, Ned Brooks, Lawrence E. Sp
</item 8>

<item 9>
Meet the Press
studios ) 3.2 Notable guests and events 4 Distribution 5 See also 6 References and footnotes 7 External links Format ( edit ) The program 's format consists of
an extended one - on - one interview with the host , and is sometimes followed by a roundtable discussion or one - on - two interview with figures in
adversarial positions , either Congressional members from opposite sides of the aisle or political commentators . Originally a half - hour program for most of
its history , the show expanded to 60 minutes starting with the September 20 , 1992 , broadcast . The program also features in - depth examinations of facts
behind political and general news stories ( particularly as part of a segment called the `` Data Download '' , introduced after Chuck Todd assumed duties as
moderator , which is conducted on a touchscreen within the main set . History ( edit ) Meet the Press set , November 1975 . On this broadcast , a sitting
American president ( Gerald Ford ) was , for the first time , a guest on a live television network news program .
</item 9>

<item 10>
Meet the Press airs on MSNBC, with audio simulcast on SiriusXM and syndication through Westwood One and C-SPAN Radio. Its format centers on an extended host
interview, sometimes followed by a roundtable or debate between opposing figures. Expanded from 30 to 60 minutes in 1992, the show later added a touchscreen
“Data Download” segment under Chuck Todd. In November 1975, Gerald Ford became the first sitting U.S. president interviewed live on a network news program.
</item 10>

<item 11>
Tim Russert moderated *Meet the Press* from December 8, 1991, until his death on June 13, 2008—the program’s longest-serving moderator. He expanded it to an
hour, emphasizing probing interviews and expert panels; by 2006, it led Sunday talk shows in ratings. His familiar sign-off, “If it’s Sunday, it’s Meet the
Press,” sometimes included cheers for his Buffalo Bills or Sabres. After Russert died of a sudden coronary throm
</item 11>

<item 12>
Meet the Press
Camera setup Multi-camera Running time 30 minutes ( 1947 -- 1992 ) 52 minutes ( 1992 -- present ) Production company ( s ) NBC News Productions Release Original
network NBC Picture format 480i ( 4 : 3 SDTV ) ( 1947 -- 2010 ) 720p ( 4 : 3 SDTV ) ( 1996 -- 2010 ) 1080i ( 16 : 9 HDTV ) ( 2010 -- present ) Original release
November 6 , 1947 ( 1947 - 11 - 06 ) -- present External links Website www.nbcnews.com/meet-the-press Meet the Press is a weekly American television news /
interview program broadcast on NBC . It is the longest - running program in television history , though the current format bears little resemblance to the debut
episode on November 6 , 1947 . Meet the Press specializes in interviews with leaders in Washington , D.C. , across the country and even the world on issues of
politics , economics , foreign policy and other public affairs , along with panel discussions that provide opinions and analysis . It originates from NBC 's
bureau in Washington , D.C.
</item 12>

<item 13>
Meet the Press
First guest : James A. Farley , the former Postmaster General of the United States and former Democratic National Committee Chair . Whittaker Chambers states
Alger Hiss was a communist on August 27 , 1948 , radio broadcast , which leads to libel suit from Hiss , the Pumpkin Papers , and Justice 's indictment of Hiss
by December 1948 . First female guest : Elizabeth Bentley , a courier for a Communist spy ring , on September 12 , 1948 . An interview with Fidel Castro aired
April 19 , 1959 . Every U.S. President since John F. Kennedy has appeared on Meet the Press , although not necessarily during his presidency . Jimmy Carter used
his appearance on January 20 , 1980 , to announce the United States ' boycott of the 1980 Summer Olympics . Ronald Reagan appeared seven times before being
elected president , but did not appear during his presidency . Bill Clinton was the guest for the 50th anniversary broadcast on November 9 , 1997 . The February
8 , 2004 , interview with George W. Bush was conducted in the Oval Office at the White House .
</item 13>

<item 14>
*Meet the Press* is a long-running American weekly public-affairs and news-analysis program created by Martha Rountree and Lawrence E. Spivak. Presented by
Chuck Todd, it is produced by NBC News in Washington, D.C. The English-language show had 70 seasons and more than 3,600 episodes by 2017; its theme, “The Pulse
of Events,” was composed by John Williams.
</item 14>

<item 15>
Meet the Press is NBC’s weekly public-affairs interview and panel program, broadcast since November 6, 1947, making it television’s longest-running program.
Created by Martha Rountree, it began as a radio show in 1945; Lawrence E. Spivak later joined as co-producer. Based in Washington, D.C., it covers politics,
economics, foreign policy, and other issues. Gerald Ford became the first sitting U.S. president to appear on a live network
</item 15>

<item 16>
David Gregory began as Meet the Press moderator on December 14, 2008, replacing Tom Brokaw, whose final broadcast was December 7. NBC political director Chuck
Todd became a contributing editor four days later. During Gregory’s tenure, ratings fell sharply: in late 2013, the program ranked third among Sunday political
talk shows in total viewers for the first time since 1992 and hit its lowest-ever ratings among viewers aged 25–54, prompting uncertainty among NBC management
about the
</item 16>

<item 17>
Meet the Press
Russert interviews General Peter Pace in 2006 . Network officials , concerned for the show 's future , turned to Tim Russert , the network 's Washington , D.C.
, bureau chief . He took over as moderator of Meet the Press on December 8 , 1991 , and remained with the program until his death on June 13 , 2008 , becoming
the longest serving moderator in the program 's history . Under Russert , the program was expanded to one hour and became less of a televised press conference ,
focusing more on Russert 's questions and comments ; Russert also engaged in longer in - depth interviews and hosted panels of experts to discuss the topics
featured in that week 's broadcast . Russert signed off each edition by saying , `` That 's all for today . We 'll be back next week . If it 's Sunday , it 's
Meet the Press . '' During the professional football season , Russert , a native of Buffalo , New York , and an avid fan of the Buffalo Bills , sometimes added
, `` Go Bills ! , '' and occasionally would ask panelists , `` How ' bout those Sabres ? ''
</item 17>

<item 18>
Meet the Press
The following week on August 17 , he moderated the entire broadcast . It was also reported on December 1 , 2008 , that the December 7 broadcast would be Brokaw
's last , with Gregory becoming the new permanent host the following Sunday . Under Gregory ( edit ) David Gregory began his tenure as moderator on December 14
, 2008 . Four days after Gregory 's first regular broadcast , on December 18 , NBC News political director Chuck Todd was named contributing editor of Meet the
Press . Throughout Gregory 's tenure as moderator , Meet the Press experienced significant ratings declines . In the final three months of 2013 , the program
placed third among the Sunday morning talk shows in total viewership , behind CBS 's Face the Nation and ABC 's This Week for the first time since 1992 ; it
also experienced the lowest ratings in the show 's entire history among the key 25 - to - 54 age viewing demographic during this period . NBC management became
uncertain as to the future direction of the program .
</item 18>

<item 19>
Meet the Press
Bureau Chief and was given `` executive oversight '' of Meet the Press . Interim Brokaw era ( edit ) NBC Nightly News anchor Brian Williams acted as moderator
of the first show following the June 15 tribute to Russert , with the same guests and subject matter that Russert was planning for when he died . Following
Russert 's death , Tom Brokaw was named the interim moderator through the 2008 general elections . Brokaw followed Russert 's tradition by signing off with ``
We 'll be back next Sunday because if it 's Sunday , it 's Meet the Press '' ( a sign - off that would continue to be used by his successors as moderator ) . In
September of that year , the show was presented with limited commercial interruption . On August 10 , David Gregory moderated the panel discussion during the
second half - hour of the broadcast , while Brokaw anchored the first half - hour from the site of the Summer Olympics in Beijing . The following week on August
17 , he moderated the entire broadcast .
</item 19>

<item 20>
Meet the Press
On May 2 , 2010 , Meet the Press became the last NBC News program to convert to high definition , and unveiled a new set consisting of large video screens
mostly used to display Washington scenery , satellite interview subjects and moderator and subject talking points , along with graphics produced for the format
. Moderators ( edit ) The following is the list of moderators for Meet the Press : Martha Rountree 1947 -- 1953 Ned Brooks 1953 -- 1965 Lawrence E. Spivak 1966
-- 1975 Bill Monroe 1975 -- 1984 Roger Mudd and Marvin Kalb ( co-moderators ) 1984 -- 1985 Marvin Kalb 1985 -- 1987 Chris Wallace 1987 -- 1988 Garrick Utley
1989 -- 1991 Tim Russert 1991 -- 2008 Tom Brokaw 2008 David Gregory 2008 -- 2014 Chuck Todd 2014 -- present On - remote broadcasts ( outside D.C. studios ) (
edit ) Date Location Event / Reason July 17 , 1988 Atlanta , Georgia 1988 Democratic National Convention August 14 , 1988 New Orleans ,
</item 20>
=== END ITEM id=9ee024adc8245cb5 ===

=== ITEM id=20dfb62744432950 ===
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
Founded on August 3 , 1900 , the company initiated operations with 12 employees . Together , Firestone and Goodyear were the largest suppliers of automotive
tires in North America for over 75 years . In 1906 Henry Ford chose Firestone for Model T original equipment tires . In 1918 , Firestone Tire and Rubber Company
of Canada was incorporated in Hamilton , Ontario and in 1922 , the first Canadian - made tire rolled off the line on September 15 . During the 1920s , Firestone
produced the Oldfield tire , named for racing driver Barney Oldfield . In 1926 , the company opened one of the world 's biggest rubber plantations in Liberia ,
West Africa , spanning more than 1 million acres . 1926 was also the year that the company opened its first Firestone Complete Auto Care store ( Firestone
Complete Auto Care is a division of Firestone that offers automotive maintenance and repair ) . In 1927 , Henry Ford and tire maven Harvey Firestone took a trip
to Los Angeles to select locations for their new factories .
</item 1>

<item 2>
Firestone Tire and Rubber Company
ISBN 978 - 0 - 15 - 692620 - 1 . Jump up ^ `` A Global Dream '' . Bridgestone Americas . Retrieved 3 August 2013 . Jump up ^ `` History of Bridgestone /
Firestone '' . Bridgestone / Firestone Canada . 2009 . Archived from the original on 10 May 2010 . Jump up ^ Firestone 8000 Tire Order by Ford Ford Chooses
Firestone for Model T Jump up ^ Canada manufactures first Firestone tire Archived 2010 - 05 - 10 at the Wayback Machine . Firestone Canada Incorporated Jump up
^ Chris Nichols ( 2013 - 03 - 01 ) . `` DispL. A. Case # 52 : L.A. 's First Firestone Tire - Los Angeles Magazine '' . Lamag.com . Retrieved 2015 - 12 - 17 .
Jump up ^ Lost Memphis Firestone Tire & Rubber Company Jump up ^ Firestone Closings Jump up ^ Peck , Merton J.
</item 2>

<item 3>
Firestone Tire and Rubber Company
Friends say Ford wanted to be near the ocean and picked Long Beach and suggested Firestone go to South Gate , California . The tiny community southeast of
Downtown was mostly agriculture at the time and Firestone found 40 acres of beanfield to house his new manufacturing plant . Architects Curlett and Beelman
created a spectacular four - storey Italianate complex , with its own power plant and gorgeous polychrome murals by Gladding McBean depicting the tire and
rubber - making process . A year after the plant opened in 1928 it doubled in size . By 1954 , when they added the Corporal guided missile to their offerings ,
the plant was nearly a million square feet . The town grew around Firestone , they named the main boulevard through town after Harvey , and Los Angeles became
the number one tire market in the country . By the mid-1970s Ford and GM had massive layoffs as Firestone and other manufacturers opened new plants in non-union
locales like Wilson , North Carolina . After much downsizing the end came in 1980 when 1,300 workers were laid off and the plant closed .
</item 3>

<item 4>
Firestone Tire and Rubber Company
Firestone tire and Rubber company - wikipedia Firestone tire and Rubber company Jump to : navigation , search Firestone Tire and Rubber Company Type Subsidiary
Industry Manufacturing Founded Akron , Ohio , United States ( August 3 , 1900 ; 117 years ago ( 1900 - 08 - 03 ) ) Founder Harvey Firestone Headquarters 200 4th
Ave S , Nashville , Tennessee , United States Area served Worldwide Key people Gordon Knapp ( CEO and President ) Bill Thompson ( COO ) Products Tires Revenue
US $ 2.09 billion ( 2004 ) Number of employees 40,000 Parent Bridgestone ( 1988 -- present ) Website firestone.com The Firestone Tire and Rubber Company is an
American tire company founded by Harvey Samuel Firestone in 1900 to supply pneumatic tires for wagons , buggies , and other forms of wheeled transportation
common in the era . Firestone soon saw the huge potential for marketing tires for automobiles . The company was a pioneer in the mass production of tires .
Harvey Firestone had a friendship with Henry Ford .
</item 4>

<item 5>
Firestone Tire and Rubber Company
The manufacturer returned in 1995 to the CART series with technical assistance from Bridgestone . Goodyear retired after 1999 , thereby leaving Firestone as the
single supplier of the IndyCar Series as of 2017 . Corporate troubles ( edit ) A service manager explains periodic recommended engine part replacements . Great
American streetcar scandal ( edit ) In 1950 , Firestone along with General Motors and Standard Oil were charged and convicted of criminal conspiracy for their
part in the Great American streetcar scandal . The scandal included purchasing streetcar systems throughout the United States and dismantling and replacing them
with buses . Firestone 500 tread separation problem ( edit ) Radial tires were introduced to the U.S. market by rivals Goodrich and Michelin in the late 1960s ,
and Firestone lacked their own radial tire . The first radial tire developed and produced by Firestone was the ill - fated Firestone 500 Radial . Manufacturing
of the new tire was performed on equipment designed to manufacture bias - ply tires . During the 1970s , Firestone experienced major problems with the Firestone
500 radial .
</item 5>

<item 6>
Firestone Tire and Rubber Company
East Los Angeles College has proposed a new satellite campus at the site . In 1928 the company built a factory in Brentford , England , a longtime Art Deco
landmark on a major route into the city . This closed in 1979 . In 1936 the company opened a plant in Memphis , Tennessee . With a work force exceeding 3,000
employees , the Memphis plant was the largest tire manufacturer in the company 's worldwide operation . On July 1 , 1963 , the company celebrated the production
of 100 million tires in Memphis . The plant was closed in 1982 . During World War II the company was called on by the U.S. Government to make artillery shells ,
aluminum kegs for food transport and rubberized military products . Firestone ranked 55th among United States corporations in the value of World War II military
production contracts . In the 1940s , Firestone was given a defense contract to produce plastic helmet liners . While outproduced by Westinghouse Electric they
still made a fair amount for the M1 Helmet .
</item 6>

<item 7>
Firestone Tire and Rubber Company
This included both general price and foreign exchange controls . When the 10 - year period came to an end in 1979 , Firestone retaliated by increasing
production , making entry less attractive . Headquarters eventually canceled expansion and failed negotiations lead to no further investments . In motorsport (
edit ) The 1911 Indianapolis 500 auto race was won by a car running Firestone tires . Firestone - shod cars won all editions of the race from 1920 to 1966 . The
company also provided tires to Formula One from 1950 to 1974 . Citing rising costs as the cause , Firestone announced its withdrawal from professional
motorsport in August 1974 with the exception of Formula 5000 and Formula One . The change was forecast to reduce Firestone 's annual race testing budget from
between $6 and $8 million dollars to around $500,000 . Shortly afterwards , Firestone extended this to a complete withdrawal by the end of the 1974 season . The
manufacturer returned in 1995 to the CART series with technical assistance from Bridgestone .
</item 7>

<item 8>
Firestone Tire and Rubber Company
The combined Bridgestone / Firestone North American operations are now based in Nashville , Tennessee . In 2008 , the companies celebrated a 20 - year
anniversary of the merger , and changed the tire division name to Bridgestone Americas Tire Operations , LLC . In 2012 , Bridgestone Americas opened a $100
million technical center in Akron . Firestone tires used for the Indianapolis 500 race . Apart from tires , several companies and divisions operate with the
Firestone brand in its name . These companies include Firestone Building Products , LLC , Firestone Industrial Products , LLC , Firestone Complete Auto Care ,
Firestone Natural Rubber Company and Firestone Specialty Products . Firestone Building Products and Firestone Industrial Products are headquartered in
Indianapolis , Indiana and operate in 23 U.S. states and ten countries , with 11,000 employees worldwide . The company reports annual sales of more than $2.5
billion . In 1972 , Firestone received a ten - year import `` concession '' by the Kenyan government to secure Firestone 's investment in a domestic tire plant
, which gave it a virtual monopoly . This included both general price and foreign exchange controls .
</item 8>

<item 9>
Firestone Tire and Rubber Company
External links ( edit ) Wikimedia Commons has media related to Firestone Tire and Rubber Company . Official website Century of Progress from the Summit Memory
Project Bridgestone Corporation Subsidiaries Firestone Diversified Products Firestone Tire and Rubber Company Firestone - Apsley Rubber Company Products
Bridgestone Picnica Helmz Facilities Firestone Tyre Factory People Harvey Samuel Firestone Related Akron Firestone Non-Skids Bridgestone Arena Bridgestone
Museum of Art Bridgestone Open Firestone and Ford tire controversy Firestone Country Club International Labor Rights Forum v Firestone Tire and Rubber Co The
Voice of Firestone WGC - Bridgestone Invitational Automotive industry in the United States Automotive industry Economy of the United States Transportation in
the United States American vehicle manufacturers ( list ) AGCO Challenger Tractor Massey Ferguson AM General American Expedition Vehicles American Growler Amp
Electric Vehicles Anteros Coachworks Arcimoto Armour Group , Inc .
</item 9>

<item 10>
Firestone Tire and Rubber Company
Harvey Firestone had a friendship with Henry Ford . Firestone used this relationship to become the original equipment supplier of Ford Motor Company automobiles
, and was also active in the replacement market . In 1988 , the company was sold to the Japanese Bridgestone Corporation . Contents ( hide ) 1 History 1.1 Early
- to - mid-20th century 1.2 Restructuring and sale to Bridgestone 2 In motorsport 3 Corporate troubles 3.1 Great American streetcar scandal 3.2 Firestone 500
tread separation problem 3.3 Liberian rubber plantation 3.4 Ford Explorer rollover problem 4 Television advertisement jingle 5 Other brands 6 See also 7
References 8 External links History ( edit ) Early - to - mid-20th century ( edit ) The First Firestone store Firestone newspaper ad from 1919 , explaining the
benefits of their cord tire . Firestone was originally based in Akron , Ohio , also the hometown of its archrival , Goodyear Tire and Rubber Company , and
another two mid-sized competitors , General Tire and Rubber and BF Goodrich .
</item 10>
=== END ITEM id=20dfb62744432950 ===

=== ITEM id=3dc5fd4b66f2eb8d ===
Gold sentences and facts:
Sentence 0: Park Sung-woong (born January 9, 1973) is a South Korean actor.
  Fact 0.0: Park Sung-woong was born on January 9, 1973.
  Fact 0.1: Park Sung-woong is a South Korean actor.
Sentence 1:  Following his acting debut in "No. 3" in 1997, Park has starred in several movies and television series, notably as a gangster in "New World" (2013) and a serial killer in "The Deal" (2015).
  Fact 1.0: Park Sung-woong made his acting debut in 'No. 3' in 1997.
  Fact 1.1: Park Sung-woong has starred in several movies and television series.
  Fact 1.2: Park Sung-woong notably starred as a gangster in 'New World' (2013).
  Fact 1.3: Park Sung-woong notably starred as a serial killer in 'The Deal' (2015).
Sentence 2: The Deal (; lit.
  Fact 2.0: The Deal's literal translation is given in the next sentence, after the 'lit.' marker.
Sentence 3:  "Murder Request") is a 2015 South Korean crime thriller film directed by Son Yong-ho.
  Fact 3.0: The literal translation of The Deal is 'Murder Request'.
  Fact 3.1: The Deal is a 2015 South Korean crime thriller film.
  Fact 3.2: The Deal was directed by Son Yong-ho.

Retrieved items:
<item 1>
The Killer (play)
The Killer (French: Tueur sans gages , sometimes translated "The Killer without Reason" or "The Killer without Cause") is a play written by Eugène Ionesco in
1958.

 It is the first of Ionesco's Berenger plays, the others being "Rhinocéros" (1959), "Exit the King" (1962), and "A Stroll in the Air" (1963).
</item 1>

<item 2>
The Price of Betrayal
The Price of Betrayal (Swedish: "Judaspengar" ) is a 1915 Swedish silent drama film directed by Victor Sjöström.
</item 2>

<item 3>
Naked Soldier
Naked Soldier (絕色武器) is a 2012 Hong Kong action film directed by Marco Mak and starring Jennifer Tse.

 It is the third installment of the "Naked" series "Naked Killer" (1992) and "Naked Weapon" (2002).
</item 3>

<item 4>
The Walker
The Walker is a 2007 American-British drama film written and directed by Paul Schrader.

 It is an independent production and is the latest installment in Schrader's "night workers" series of films, starting with "Taxi Driver" in 1976, followed by
"American Gigolo" in 1980 and "Light Sleeper" in 1992.
</item 4>

<item 5>
The Boys Who Cried Wolf
The Boys Who Cried Wolf (), also known as The Shepherd, is a 2015 South Korean crime thriller drama film.

 Written and directed by Kim Jin-hwang in his first feature-length for his Korean Academy of Film Arts (KAFA)'s final year undergraduate film project, it
depicts how a former stage actor becomes involved in a murder case.
</item 5>

<item 6>
A Violent Prosecutor
A Violent Prosecutor is a 2016 South Korean crime film directed by Lee Il-hyung, produced by Guk Su Ran and starring Hwang Jung-min, Kang Dong-won, Lee Sung-min
and Park Sung-woong.

 It was released in South Korea on February 3, 2016 by Showbox.
</item 6>

<item 7>
Hidden Identity (TV series)
Hidden Identity () is a 2015 South Korean television series starring Kim Bum, Park Sung-woong, Yoon So-yi and Lee Won-jong.

 It aired on tvN from June 16 to August 4, 2015 on Mondays and Tuesdays at 23:00 for 16 episodes.
</item 7>

<item 8>
The Deal (2015 film)
The Deal (; lit.

 "Murder Request") is a 2015 South Korean crime thriller film directed by Son Yong-ho.
</item 8>

<item 9>
Rainbow Eyes
Rainbow Eyes () is a 2007 South Korean crime thriller film directed by Yang Yun-ho.

 The story follows a police inspector who discovers that his friend is now a serial killer.The movie was remade into a thailand thriller named 'Cheun'.
</item 9>

<item 10>
Ms Panda and Mr Hedgehog
Panda and Hedgehog () is a 2012 South Korean romantic comedy television series starring Lee Donghae of Super Junior and Yoon Seung-ah.

 Produced by Song Hae-sung's TV production venture Lion Fish, it aired on Channel A from August 18 to October 7, 2012 on Saturdays and Sundays at 21:55 for 16
episodes.
</item 10>

<item 11>
The Swindlers (2017 film)
The Swindlers is an upcoming South Korean crime drama film directed by Jang Chang-won.

 The film stars Hyun Bin, Yoo Ji-tae, Bae Seong-woo, Park Sung-woong, Nana and Ahn Se-ha.
</item 11>

<item 12>
Fatal Intuition
Fatal Intuition (; lit.

 "It's Him") is a 2015 South Korean crime thriller film written and directed by Yun Jun-hyeong.
</item 12>

<item 13>
Black (TV series)
Black () is an upcoming fantasy-thriller South Korean television series starring Song Seung-heon, Go Ara, Lee El and Kim Dong-jun.

 It is set to air on OCN starting October 14, 2017 on Saturdays and Sundays at 22:20 (KST) time slot, replacing "Save Me".
</item 13>

<item 14>
A Company Man
A Company Man () is a 2012 South Korean action thriller film starring So Ji-sub, Lee Mi-yeon, Kwak Do-won and Kim Dong-jun.

 It is about a hitman who find himself targeted by his ex-employers after he falls in love with a single mother and quits his job.
</item 14>

<item 15>
Deadfall (2012 film)
Deadfall is a 2012 American crime drama film directed by Stefan Ruzowitzky, written by Zach Dean and starring Eric Bana, Olivia Wilde, and Charlie Hunnam.
</item 15>

<item 16>
The Conman
The Conman is a 1998 Hong Kong action comedy film directed by Wong Jing and starring Andy Lau, Athena Chu and Nick Cheung.

 Despite the Chinese title, which translates as "Knight of Gamblers 1999", Andy Lau does not reprise his role as the "Knight of Gamblers" from the "God of
Gamblers" series, which was also directed by Wong Jing.

 The film was followed by a sequel "The Conmen in Vegas", which Lau and Cheung return with new cast members Natalis Chan, Kelly Lin, Meggie Yu and Alex Man.
</item 16>

<item 17>
Deep Trap
Deep Trap () (previously known as Exchange) is a 2015 South Korean crime thriller film starring Ma Dong-seok, Jo Han-sun and Kim Min-kyung, and directed by Kwon
Hyung-jin.

 Based on an actual SNS crime, it depicts the terror experienced by a married couple while on a trip to an isolated island.

 It won Best Film Award in the Orient Express section at the Fantasporto in 2016.
</item 17>

<item 18>
Office (2015 South Korean film)
Office (오피스 ) is 2015 South Korean slasher-thriller film directed by Hong Won-chan and starring Go Ah-sung and Park Sung-woong.

 It is about a detective trying to figure out why a mild-mannered man has killed his family and is targeting his co-workers.

 The film premiered at the Midnight Screenings section of the 2015 Cannes Film Festival.
</item 18>

<item 19>
The Assassin (2015 film)
The Assassin (; or: "The Assassin Niè Yǐnniáng") is a 2015 wuxia film directed by Taiwanese director Hou Hsiao-hsien.

 A Taiwan/China/Hong Kong co-production, it was an official selection in the main competition section at the 2015 Cannes Film Festival.

 At Cannes, Hou won the award for Best Director.

 It was released in China and Hong Kong on 27 August, and a day later in Taiwan on 28 August 2015.

 It was selected as the Taiwanese entry for the Best Foreign Language Film at the 88th Academy Awards but it was not nominated.
</item 19>

<item 20>
Park Sung-woong
Park Sung-woong (born January 9, 1973) is a South Korean actor.

 Following his acting debut in "No. 3" in 1997, Park has starred in several movies and television series, notably as a gangster in "New World" (2013) and a
serial killer in "The Deal" (2015).
</item 20>
=== END ITEM id=3dc5fd4b66f2eb8d ===

=== ITEM id=8fbd746f9781e450 ===
Gold sentences and facts:
Sentence 0: 1924 Winter Olympics medal table Rank NOC Gold Silver Bronze Total Norway ( NOR ) 7 6 17 Finland ( FIN ) 11 Austria ( AUT ) 0 Switzerland ( SUI ) 0 United States ( USA ) 6 Great Britain ( GBR ) 7 Sweden ( SWE ) 0 8 Canada ( CAN ) 0 0 9 France ( FRA ) * 0 0 10 Belgium ( BEL ) 0 0 Total ( 10 NOCs ) 16 16 17 49
  Fact 0.0: The 1924 Winter Olympics medal table has the columns Rank, NOC, Gold, Silver, Bronze, and Total.
  Fact 0.1: The medal table lists Norway (NOR) with the values 7, 6, and 17.
  Fact 0.2: The medal table lists Finland (FIN) with the value 11.
  Fact 0.3: The medal table lists Austria (AUT) with the value 0.
  Fact 0.4: The medal table lists Switzerland (SUI) with the value 0.
  Fact 0.5: The medal table lists United States (USA) with the value 6.
  Fact 0.6: The medal table lists Great Britain (GBR) with the value 7.
  Fact 0.7: The medal table lists Sweden (SWE) with the values 0 and 8.
  Fact 0.8: The medal table lists Canada (CAN) with the values 0, 0, and 9.
  Fact 0.9: The medal table lists France (FRA), marked with an asterisk, with the values 0, 0, and 10.
  Fact 0.10: The medal table lists Belgium (BEL) with the values 0 and 0.
  Fact 0.11: The medal table's total row for the 10 NOCs lists the values 16, 16, 17, and 49.
Sentence 1: The 1924 Winter Olympics , officially known as the I Olympic Winter Games , and known at the time as Semaine Internationale des Sports d'Hiver ( `` International Winter Sports Week '' ) , was a winter multi-sport event held in Chamonix , France , from 25 January to 5 February 1924 . Norway topped the table , collecting seventeen medals in total , including four gold , three of which were won by Thorleif Haug in the nordic combined and cross-country skiing events . Norway also achieved two podium sweeps , winning all three medals in both the 50 km cross-country skiing and the nordic combined . This remained a record at the Winter Olympics until 2014 .
  Fact 1.0: The 1924 Winter Olympics was officially known as the I Olympic Winter Games.
  Fact 1.1: At the time, the 1924 Winter Olympics was known as Semaine Internationale des Sports d'Hiver ("International Winter Sports Week").
  Fact 1.2: The 1924 Winter Olympics was a winter multi-sport event.
  Fact 1.3: The 1924 Winter Olympics was held in Chamonix, France.
  Fact 1.4: The 1924 Winter Olympics was held from 25 January to 5 February 1924.
  Fact 1.5: Norway topped the medal table of the 1924 Winter Olympics.
  Fact 1.6: Norway collected seventeen medals in total at the 1924 Winter Olympics.
  Fact 1.7: Norway collected four gold medals at the 1924 Winter Olympics.
  Fact 1.8: Three of Norway's four gold medals at the 1924 Winter Olympics were won by Thorleif Haug.
  Fact 1.9: Thorleif Haug won his gold medals in the nordic combined and cross-country skiing events.
  Fact 1.10: Norway achieved two podium sweeps at the 1924 Winter Olympics.
  Fact 1.11: Norway won all three medals in the 50 km cross-country skiing event at the 1924 Winter Olympics.
  Fact 1.12: Norway won all three medals in the nordic combined event at the 1924 Winter Olympics.
  Fact 1.13: Norway's two podium sweeps at the 1924 Winter Olympics remained a record at the Winter Olympics until 2014.

Retrieved items:
<item 1>
1924 Winter Olympics medal table
International Olympic Committee . Archived from the original on 4 December 2008 . Retrieved 22 October 2017 . ( hide ) Olympic Games medal tables Olympic medal
All - time Olympic Games medal table Pierre de Coubertin medal Intercalated Games ( 1906 ) Summer Olympic Games 1896 1900 1904 1908 1912 1920 1924 1928 1932
1936 1948 1952 1956 1960 1964 1968 1972 1976 1980 1984 1988 1992 2000 2008 2012 2016 Winter Olympic Games 1924 1928 1932 1936 1948 1952 1956 1960 1964 1968 1972
1976 1980 1984 1988 1992 1998 2002 2006 2014 2018 Lists of Olympic medalists List of stripped Olympic medals List of Olympic medals by host nation List of ties
for medals at the Olympics Retrieved from `` https://en.wikipedia.
</item 1>

<item 2>
2018 Winter Olympics
Moritz 1952 Oslo 1956 Cortina d'Ampezzo 1960 Squaw Valley 1964 Innsbruck 1968 Grenoble 1972 Sapporo 1976 Innsbruck 1980 Lake Placid 1984 Sarajevo 1988 Calgary
1992 Albertville 1994 Lillehammer 1998 Nagano 2002 Salt Lake City 2006 Turin 2010 Vancouver 2014 Sochi 2018 Pyeongchang 2022 Beijing 2026 TBD 2030 TBD Ancient
Olympic Games Intercalated Games 1906 Paralympic Games Youth Olympic Games Events at the 2018 Winter Olympics ( PyeongChang , South Korea ) Alpine skiing
Biathlon Bobsleigh Cross-country skiing Curling Figure skating Freestyle skiing Ice hockey men women Luge Nordic combined Short track speed skating Skeleton Ski
jumping Snowboarding Speed skating Nations at the 2018 Winter Olympics in Pyeongchang , South Korea Africa Eritrea Kenya Madagascar Morocco South Africa Togo
Americas Argentina Bermuda Bolivia Brazil Canada Chile Colombia Dominica Ecuador Mexico Peru Puerto Rico United States Asia China Hong Kong India Iran Japan
Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia
</item 2>

<item 3>
1924 Winter Olympics medal table
Sports Reference . Archived from the original on 25 August 2017 . Retrieved 25 August 2017 . Jump up ^ Mallon , Bill ; Heijmans , Jereon ( 2011 ) . Historical
Dictionary of the Olympic Movement . Plymouth , UK : Scarecrow Press . p. 46 . ISBN 978 - 0 - 8108 - 7522 - 7 . Archived from the original on 14 October 2017 .
Jump up ^ `` Official Report of the 1924 Olympic Games ( PDF ) ( in French ) . International Olympic Committee . 1924 . p. 662 . Archived ( PDF ) from the
original on 26 February 2016 . Jump up ^ Jorsett , Per ( 13 February 2009 ) . `` Thorleif Haug '' . Norsk biografisk leksikon ( in Norwegian ) . Oslo :
Kunnskapsforlaget . Archived from the original on 21 September 2017 . Retrieved 20 September 2017 .
</item 3>

<item 4>
2018 Winter Olympics
Mexico Peru Puerto Rico United States Asia China Hong Kong India Iran Japan Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia North Korea Pakistan Philippines
Singapore South Korea Chinese Taipei Thailand Timor - Leste Uzbekistan Europe Albania Andorra Armenia Austria Azerbaijan Belarus Belgium Bosnia and Herzegovina
Bulgaria Croatia Cyprus Czech Republic Denmark Estonia Finland France Georgia Germany Great Britain Greece Hungary Iceland Ireland Israel Italy Kosovo Latvia
Liechtenstein Lithuania Luxembourg Macedonia Malta Moldova Monaco Montenegro Netherlands Norway Poland Portugal Romania San Marino Serbia Slovakia Slovenia
Spain Sweden Switzerland Turkey Ukraine Oceania Australia New Zealand Other Olympic Athletes from Russia Venues of the 2018 Winter Olympics Pyeongchang Mountain
Cluster Alpensia Biathlon Centre Cross-Country Centre Ski Jumping Centre Convention Centre IBC Alpensia Sliding Centre Yongpyong Alpine Centre Pyeongchang
Olympic Stadium Pyeongchang Olympic Village Bokwang Phoenix Park Stand - alone venues : Jeongseon Alpine Centre Phoenix Snow Park Gangneung Coastal Cluster
Gangneung Olympic Park Gangneung Curling Centre Gangneung Hockey Centre Gangneung Ice Arena Gangneung Oval Kwandong Hockey Centre Gangneung Olympic Village
Italics indicate non-competition venues .
</item 4>

<item 5>
1924 Winter Olympics medal table
wikipedia.org/w/index.php?title=1924_Winter_Olympics_medal_table&oldid=824811466 '' Categories : 1924 Winter Olympics Winter Olympics medal tables Hidden
categories : CS1 French - language sources ( fr ) CS1 Norwegian - language sources ( no ) Use dmy dates from October 2017 Use British English from October 2017
Featured lists Talk Contents About Wikipedia Беларуская Български Català Čeština Deutsch Español Esperanto فارسی Français 한국어 हिन्दी Magyar Македонски
Nederlands 日本 語 Polski Português Русский Slovenščina Suomi Svenska ไทย Türkçe Українська اردو 中文 17 more Edit links This page was last edited on 9 February 2018
, at 17 : 05 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to
the Terms of Use and Privacy Policy .
</item 5>

<item 6>
Figure skating at the 2018 Winter Olympics – Ladies' singles
17 May 2016 . Retrieved 20 January 2018 . Jump up ^ `` Extract from ISU Communication 2097 '' . www.iceskating.org.uk/ . National Ice Skating Association ( UK )
. Retrieved 20 January 2018 . Jump up ^ Short program results Jump up ^ Free skating results Jump up ^ Final results Olympic champions in figure skating --
Ladies ' singles 1908 : Madge Syers ( GBR ) 1920 : Magda Julin ( SWE ) 1924 : Herma Szabo ( AUT ) 1928 : Sonja Henie ( NOR ) 1932 : Sonja Henie ( NOR ) 1936 :
Sonja Henie ( NOR ) 1948 : Barbara Ann Scott ( CAN ) 1952 : Jeannette Altwegg ( GBR ) 1956 : Tenley Albright ( USA ) 1960 : Carol Heiss ( USA ) 1964 : Sjoukje
Dijkstra ( NED ) 1968 : Peggy Fleming ( USA ) 1972 : Trixi Schuba ( AUT ) 1976 : Dorothy
</item 6>

<item 7>
2018 Winter Olympics
North Korean athletes will be allowed to cross the DMZ into South Korea since two North Korean figure skaters qualified . North Korea agreed in negotiations
with South Korea to send the qualified athletes for the Winter Olympics . Russia 's status remained unclear due to the state - sponsored doping scandal . On 5
December 2017 it was announced that the Russian Olympic Committee was suspended effective immediately . Individual athletes who qualified and can demonstrate
they have complied with the IOC 's doping regulations will be allowed to compete as `` Olympic Athletes from Russia , '' ( OAR ) under a neutral flag and with
the Olympic anthem played in any ceremony . ( hide ) Participating National Olympic Committees Albania Andorra Argentina Armenia Australia Austria Azerbaijan
Belarus Belgium Bermuda Bolivia Bosnia and Herzegovina Brazil Bulgaria Canada Chile China Colombia Croatia Cyprus Czech Republic Denmark Dominica Ecuador
Eritrea Estonia Finland France Georgia Germany Great Britain Greece Hong Kong Hungary Iceland India Iran Ireland Israel Italy Japan Kazakhstan Kenya Kosovo
Kyrgyzstan Latvia Lebanon Liechtenstein Lithuania Luxembourg Macedonia Madagascar Malaysia Malta Mexico Moldova Monaco Mongolia Montenegro Morocco Netherlands
New Zealand North Korea Norway Olympic Athletes from Russia Pakistan Peru Philippines Poland Portugal Puerto Rico Romania San Marino Serbia Singapore Slovakia
Slovenia South Africa South Korea ( host ) Spain Sweden
</item 7>

<item 8>
1924 Winter Olympics medal table
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 8>

<item 9>
1924 Winter Olympics medal table
1924 Winter Olympics medal table - wikipedia 1924 Winter Olympics medal table Jump to : navigation , search Publicity poster for the event The 1924 Winter
Olympics , officially known as the I Olympic Winter Games , and known at the time as Semaine Internationale des Sports d'Hiver ( `` International Winter Sports
Week '' ) , was a winter multi-sport event held in Chamonix , France , from 25 January to 5 February 1924 . Norway topped the table , collecting seventeen
medals in total , including four gold , three of which were won by Thorleif Haug in the nordic combined and cross-country skiing events . Norway also achieved
two podium sweeps , winning all three medals in both the 50 km cross-country skiing and the nordic combined . This remained a record at the Winter Olympics
until 2014 . When it was held , the games were not formally recognised as being the Olympics , but acknowledged that they were held under the `` high patronage
of the International Olympic Committee '' . Partly due to this , varying figures are reported for the number of participants .
</item 9>

<item 10>
2018 Winter Olympics
Numbers in parentheses indicate the number of medal events contested in each sports discipline . Alpine skiing ( 11 ) ( details ) Biathlon ( 11 ) ( details )
Bobsleigh ( 3 ) ( details ) Cross-country skiing ( 12 ) ( details ) Curling ( 3 ) ( details ) Figure skating ( 5 ) ( details ) Freestyle skiing ( 10 ) ( details
) Ice hockey ( 2 ) ( details ) Luge ( 4 ) ( details ) Nordic combined ( 3 ) ( details ) Short track speed skating ( 8 ) ( details ) Skeleton ( 2 ) ( details )
Ski jumping ( 4 ) ( details ) Snowboarding ( 10 ) ( details ) Speed skating ( 14 ) ( details ) Participating national Olympic committees ( edit ) A total of 90
teams have qualified at least one athlete so far ( 89 nations , and the delegation from Russia which will compete under the IOC flag ) . Ecuador , Eritrea ,
Kosovo , Malaysia , and Singapore are scheduled to make their Winter Olympics debut if they decide to participate .
</item 10>

<item 11>
1924 Winter Olympics medal table
Partly due to this , varying figures are reported for the number of participants . The International Olympic Committee ( IOC ) website suggests that 258
athletes from 16 nations participated in 16 events across 9 sports . In contrast , the Sports - Reference website lists 313 participants from 19 countries .
Bill Mallon , a prominent Olympic Games historian , quotes a figure of 291 competitors in his Historical Dictionary of the Olympic Movement . Meanwhile the
official report for the 1924 Summer and Winter Olympics listed 293 athletes from 17 nations . Finland placed second on the table , collecting four gold medals
amongst a total of eleven . Clas Thunberg won five of their medals , achieving a medal in each of the speed skating events he took part in ; collecting three
gold medals , one silver and one bronze . Eight of the competing nations achieved at least one gold medal , with only Belgium and the hosts , France , medalling
without winning a gold medal . One medal was reallocated in 1974 ; during the games , Thorleif Haug of Norway had been awarded the bronze medal in ski jumping ,
along with his three gold medals .
</item 11>

<item 12>
1924 Winter Olympics medal table
The number of silver medals is taken into consideration next and then the number of bronze medals . If nations are still tied , equal ranking is given and they
are listed alphabetically . Two bronze medals were awarded in the 500 metres speed skating event for the third place tie .
</item 12>

<item 13>
2018 Winter Olympics
Louis 1908 London 1912 Stockholm 1916 Berlin 1920 Antwerp 1924 Paris 1928 Amsterdam 1932 Los Angeles 1936 Berlin 1940 Tokyo 1944 London 1948 London 1952
Helsinki 1956 Melbourne 1960 Rome 1964 Tokyo 1968 Mexico City 1972 Munich 1976 Montreal 1980 Moscow 1984 Los Angeles 1988 Seoul 1992 Barcelona 1996 Atlanta 2000
Sydney 2004 Athens 2008 Beijing 2012 London 2016 Rio de Janeiro 2020 Tokyo 2024 Paris 2028 Los Angeles 2032 TBD Winter Games 1924 Chamonix 1928 St. Moritz 1932
Lake Placid 1936 Garmisch - Partenkirchen 1940 Sapporo 1944 Cortina d'Ampezzo 1948 St.
</item 13>

<item 14>
1924 Winter Olympics medal table
References ( edit ) ^ Jump up to : `` 1924 Medal Tally '' . Topend Sports . Archived from the original on 25 August 2017 . Retrieved 25 August 2017 . ^ Jump up
to : `` Chamonix 1924 '' . International Olympic Committee . Archived from the original on 1 September 2017 . Retrieved 24 August 2017 . Jump up ^ BMallon ( 18
February 2014 ) . `` Netherlands Speed Skating Medal Sweeps '' . OlympStats . Archived from the original on 25 August 2017 . Retrieved 25 August 2017 . Jump up
^ `` Bergsma breaks Olympic record to lead fourth Dutch medal sweep '' . Xinhuanet. 19 February 2014 . Archived from the original on 23 September 2015 .
Retrieved 25 August 2017 . ^ Jump up to : `` 1924 Chamonix Winter Games '' . Sports Reference . Archived from the original on 25 August 2017 .
</item 14>

<item 15>
1924 Winter Olympics medal table
A Norwegian historian discovered that there had been a scoring error , and an American , Anders Haugen , had actually finished in third place . As Haug had died
in 1934 , his daughter presented Haugen , aged 83 , with his medal . In the official report , the classification of nations is ranked not by medals , but rather
by `` points '' , which were awarded for each position from first to sixth ; not exclusively for gold , silver and bronze . Due to this , Czechoslovakia were
included in the table ahead of Belgium , due to two fourth - place finishes , one fifth and one sixth . Italy were also present , in twelfth , for their
solitary sixth place . Contents ( hide ) 1 Medal table 2 See also 3 Notes 4 References Medal table ( edit ) Clas Thunberg won five speed skating medals at the
games for Finland . The medal table is based on information provided by the IOC and is consistent with IOC convention in its published medal tables . By default
, the table is ordered by the number of gold medals the athletes from a nation have won ( in this context , a nation is an entity represented by a National
Olympic Committee ) .
</item 15>

<item 16>
Figure skating at the 2018 Winter Olympics – Ladies' singles
Fleming ( USA ) 1972 : Trixi Schuba ( AUT ) 1976 : Dorothy Hamill ( USA ) 1980 : Anett Pötzsch ( GDR ) 1984 : Katarina Witt ( GDR ) 1988 : Katarina Witt ( GDR )
1992 : Kristi Yamaguchi ( USA ) 1994 : Oksana Baiul ( UKR ) 1998 : Tara Lipinski ( USA ) 2002 : Sarah Hughes ( USA ) 2006 : Shizuka Arakawa ( JPN ) 2010 : Yuna
Kim ( KOR ) 2014 : Adelina Sotnikova ( RUS ) 2018 : Alina Zagitova ( OAR ) Record scores in figure skating Combined total ( Total ) Short program ( SP ) Free
skating ( FS ) Short dance ( SD ) Free dance ( FD ) Juniors ( J ) Men Total : Yuzuru Hanyu 330.43 SP : Yuzuru Hanyu 112.72 FS : Yuzuru Hanyu 223.
</item 16>

<item 17>
1924 Winter Olympics medal table
Two bronze medals were awarded in the 500 metres speed skating event for the third place tie . Key * Host nation ( France ) 1924 Winter Olympics medal table
Rank NOC Gold Silver Bronze Total Norway ( NOR ) 7 6 17 Finland ( FIN ) 11 Austria ( AUT ) 0 Switzerland ( SUI ) 0 United States ( USA ) 6 Great Britain ( GBR )
7 Sweden ( SWE ) 0 8 Canada ( CAN ) 0 0 9 France ( FRA ) * 0 0 10 Belgium ( BEL ) 0 0 Total ( 10 NOCs ) 16 16 17 49 See also ( edit ) List of 1924 Winter
Olympics medal winners Notes ( edit ) Jump up ^ No country achieved more than two podium sweeps until the Netherlands in 2014 , but the record was tied prior to
that ; by Norway themselves in 1928 and 1932 , the Soviet Union in 1964 , East Germany in 1972 and 1984 , and Germany in 1998 . References ( edit ) ^ Jump up to
: `` 1924 Medal Tally '' .
</item 17>

<item 18>
Beijing
Cancelled due to World War II Summer Paralympic Games host cities 1960 : Rome 1964 : Tokyo 1968 : Tel Aviv 1972 : Heidelberg 1976 : Toronto 1980 : Arnhem 1984 :
New York City / Stoke Mandeville 1988 : Seoul 1992 : Barcelona / Madrid 1996 : Atlanta 2000 : Sydney 2004 : Athens 2008 : Beijing 2012 : London 2016 : Rio de
Janeiro 2020 : Tokyo 2024 : Paris 2028 : Los Angeles Winter Olympic Games host cities 1924 : Chamonix 1928 : St. Moritz 1932 : Lake Placid 1936 : Garmisch -
Partenkirchen 1940 : Cancelled due to World War II 1944 : Cancelled due to World War II 1948 : St. Moritz 1952 : Oslo 1956 : Cortina d'Ampezzo 1960 : Squaw
Valley 1964 : Innsbruck 1968 : Grenoble 1972 : Sapporo 1976 : Innsbruck 1980 : Lake Placid
</item 18>

<item 19>
Bermuda at the 2018 Winter Olympics
14 May 2017 . Retrieved 16 December 2017 . Nations at the 2018 Winter Olympics in Pyeongchang , South Korea Africa Eritrea Ghana Kenya Madagascar Morocco
Nigeria South Africa Togo Americas Argentina Bermuda Bolivia Brazil Canada Chile Colombia Ecuador Jamaica Mexico Puerto Rico United States Asia China East Timor
Hong Kong India Iran Japan Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia North Korea Pakistan Philippines Singapore South Korea Chinese Taipei Thailand
Uzbekistan Europe Albania Andorra Armenia Austria Azerbaijan Belarus Belgium Bosnia and Herzegovina Bulgaria Croatia Cyprus Czech Republic Denmark Estonia
Finland France Georgia Germany Great Britain Greece Hungary Iceland Ireland Israel Italy Kosovo Latvia Liechtenstein Lithuania Luxembourg Macedonia Malta
Moldova Monaco Montenegro Netherlands Norway Poland Portugal Romania San Marino Serbia Slovakia Slovenia Spain Sweden Switzerland Turkey Ukraine Oceania
Australia New Zealand Tonga Other Korea Olympic Athletes from Russia Bermuda at the Olympics Summer Olympic Games 1936 1948 1952 1956 1960 1964 1968 1972 1976
1980 1984 1992 2000 2008 2012 2016 Winter Olympic Games 1992 1994 1998 2002 2006 2014 2018 Bermuda did not participate in 1980 due to a boycott .
</item 19>

<item 20>
1924 Winter Olympics medal table
Retrieved 20 September 2017 . Jump up ^ `` Anders Haugen 's belated bronze medal '' . Ski Jumping Hill Archive. 5 January 2006 . Archived from the original on
21 September 2017 . Retrieved 20 September 2017 . Jump up ^ `` Anders Haugen , Olympian ; Medal Was Delayed 50 Years '' . The New York Times . AP . 19 April
1984 . Archived from the original on 20 September 2017 . Jump up ^ `` Official Report of the 1924 Olympic Games ( PDF ) ( in French ) . International Olympic
Committee . 1924 . p. 661 . Archived ( PDF ) from the original on 26 February 2016 . Jump up ^ `` Chamonix 1924 / Speed Skating / 500m Men '' . International
Olympic Committee . Archived from the original on 27 March 2017 . Retrieved 25 August 2017 . Jump up ^ `` International Olympic Committee -- Chamonix 1924 Medal
Table '' . International Olympic Committee .
</item 20>
=== END ITEM id=8fbd746f9781e450 ===
