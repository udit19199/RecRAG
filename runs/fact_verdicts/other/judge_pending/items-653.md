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

=== ITEM id=bfad2ff6803eb996 ===
Gold sentences and facts:
Sentence 0: In 2012 , Maryse was featured on the cover of Le Journal de Montréal , and on MDA Show of Strength with The Miz and other celebrities . In 2015 , Ouellet had roles in Sharknado 3 : Oh Hell No ! and in Santa 's Little Helper , the latter starring Ouellet 's husband , The Miz . In the same year , she appeared on the E ! reality television series WAGS . In 2016 , it was announced that Maryse would appear as a main cast member on the sixth season of Total Divas , which prompted her return to WWE . In June 2017 , Maryse along with Miz were cover of the DUB Magazine with a Jeep car . In 2018 , Maryse along with The Miz will star in a reality television series titled Miz & Mrs .
  Fact 0.0: In 2012, Maryse was featured on the cover of Le Journal de Montréal.
  Fact 0.1: In 2012, Maryse was featured on MDA Show of Strength with The Miz.
  Fact 0.2: In 2012, Maryse was featured on MDA Show of Strength with other celebrities.
  Fact 0.3: In 2015, Ouellet had a role in Sharknado 3: Oh Hell No!
  Fact 0.4: In 2015, Ouellet had a role in Santa's Little Helper.
  Fact 0.5: Santa's Little Helper starred Ouellet's husband, The Miz.
  Fact 0.6: In 2015, Ouellet appeared on the E! reality television series WAGS.
  Fact 0.7: In 2016, it was announced that Maryse would appear as a main cast member on the sixth season of Total Divas.
  Fact 0.8: The 2016 announcement prompted Maryse's return to WWE.
  Fact 0.9: In June 2017, Maryse and Miz were on the cover of DUB Magazine with a Jeep car.
  Fact 0.10: In 2018, Maryse and The Miz will star in a reality television series titled Miz & Mrs.
Sentence 1: In late - 2011 , she announced plans for a clothing and jewelry line called House of Maryse , and later began working as a realtor . In November 2016 , she began starring in the reality television series Total Divas on E ! as part of the main cast . She and her husband The Miz will also star in their own reality show titled Miz & Mrs. that will premiere in 2018 .
  Fact 1.0: In late 2011, Maryse announced plans for a clothing and jewelry line called House of Maryse.
  Fact 1.1: Maryse later began working as a realtor.
  Fact 1.2: In November 2016, Maryse began starring in the reality television series Total Divas on E! as part of the main cast.
  Fact 1.3: Maryse and her husband The Miz will also star in their own reality show titled Miz & Mrs.
  Fact 1.4: The reality show Miz & Mrs. will premiere in 2018.

Retrieved items:
<item 1>
Maryse Ouellet
On February 21 episode of SmackDown , Maryse was again hit by Nikki and Natalya backstage during their Falls Count Anywhere match , leading to Maryse attacking
Bella with a lead pipe and causing her to lose the match . On February 28 episode of SmackDown , during the Miz TV segment , Maryse slapped Nikki 's then real -
life boyfriend John Cena , causing Nikki to confront her . On March 7 episode of SmackDown , Maryse and Miz attacked Nikki and Cena after they won a match
against James Ellsworth and Carmella . On March 14 episode of SmackDown , after another showdown between the couples , SmackDown General Manager Daniel Bryan
announced a mixed tag team match at WrestleMania 33 . Maryse and Miz would ultimately lose in what was Maryse 's first match in over six years . On April 10 ,
Maryse was drafted to the Raw brand along with Miz as part of the `` Superstar Shake Up '' , where they made their debut on the same night dressed as Bella and
Cena , before being confronted by the Intercontinental Champion Dean Ambrose .
</item 1>

<item 2>
Maryse Ouellet
Following a hiatus due to the shoot of a WWE film , Maryse returned to WWE television on the June 27 episode of Raw , where she helped Miz to retain his
championship against Kane after she faked an ankle injury . After being drafted to Smackdown as part of the 2016 WWE draft which took place on July 19 , Ouellet
made her first appearance for the brand on July 26 , where she co-hosted a Miz TV segment along her husband before being interrupted by Randy Orton , who
challenged Miz to a non-title match , in which he was subsequently defeated . At Backlash , Maryse successfully helped Miz to retain the Intercontinental
Championship by spraying something at Dolph Ziggler whilst Miz distracted the referee . The following week , SmackDown General Manager Daniel Bryan announced a
rematch for the championship due Maryse 's interference at Backlash . On September 20 , Miz retained the championship over Ziggler .
</item 2>

<item 3>
Maryse Ouellet
In late - 2011 , she announced plans for a clothing and jewelry line called House of Maryse , and later began working as a realtor . In November 2016 , she
began starring in the reality television series Total Divas on E ! as part of the main cast . She and her husband The Miz will also star in their own reality
show titled Miz & Mrs. that will premiere in 2018 . Contents ( hide ) 1 Early life and career 2 Professional wrestling career 2.1 World Wrestling Entertainment
/ WWE 2.1. 1 Diva Search and developmental territories ( 2006 -- 2007 ) 2.1. 2 Early feuds ( 2006 -- 2008 ) 2.1. 3 Divas Champion ( 2008 -- 2010 ) 2.1. 4
Managing Ted DiBiase and departure ( 2010 -- 2011 ) 2.2 Independent circuit ( 2012 ) 2.3 Return to WWE 2.3.
</item 3>

<item 4>
Maryse Ouellet
. TMZ . February 22 , 2014 . Retrieved March 21 , 2014 . Jump up ^ `` The Miz and Maryse are expecting their first child '' . Retrieved March 19 , 2018 . Jump
up ^ Waldman , Jon ( April 25 , 2009 ) . `` Smackdown : UK gets a strong episode of SD ! '' . Slam ! Sports . Canadian Online Explorer . Retrieved February 14 ,
2010 . Jump up ^ David , Stephens ( January 4 , 2010 ) . `` WWE Raw Results -- 1 / 4 / 10 '' . WrestleView . Retrieved April 9 , 2016 . Jump up ^ David ,
Stephens ( May 17 , 2010 ) . `` WWE Raw Results -- 5 / 17 / 10 '' . WrestleView . Retrieved April 9 , 2016 . Jump up ^ Tedesco , Mike ( December 26 , 2008 ) .
</item 4>

<item 5>
Maryse Ouellet
E ! Online . Retrieved December 23 , 2017 . Jump up ^ `` Maryse Ouellet profile on famousVcard '' . Jump up ^ `` Maryse talks WWE release , restraining order ,
Divas Legend she wants to work with '' . Pro Wrestling Torch . January 5 , 2012 . Retrieved April 12 , 2012 . Jump up ^ `` More Diva dreams come true '' . WWE .
August 24 , 2006 . Retrieved June 27 , 2016 . Jump up ^ Nesbitt , Cherylann . `` Mike `` The Miz '' Mizanin Knows His Fiance is hotter `` . MTV . Retrieved
August 31 , 2013 . Jump up ^ Donnelly , Matthew Scott . `` Mike ' The Miz ' Mizanin ties the knot with a fellow WWE Champ '' . MTV . Retrieved March 21 , 2014 .
Jump up ^ `` WWE Superstar The Miz -- My Wedding Was Awesome ! '' . TMZ . February 22 , 2014 .
</item 5>

<item 6>
Maryse Ouellet
Retrieved November 8 , 2016 . Jump up ^ Martin , Adam . `` WWE Smackdown Results -- 11 / 15 / 16 ( Live from Wilkes - Barre , 900th episode , The Undertaker and
Edge return ) '' . WrestleView . Retrieved November 15 , 2016 . Jump up ^ `` Intercontinental Champion The Miz def . Apollo Crews '' . WWE.com . Retrieved
December 21 , 2016 . Jump up ^ `` 12 / 27 WWE Smackdown LIVE -- Parks 's Complete , Real - Time Report , including three title matches , John Cena 's return ''
. Pro Wrestling Torch . Retrieved December 28 , 2016 . Jump up ^ Parks , Greg . `` 1 / 3 WWE Smackdown LIVE -- Parks 's Ongoing , Real - Time Report , including
Miz vs. Ambrose for the I.C. Title '' . Pro Wrestling Torch . Retrieved January 3 , 2017 . Jump up ^ `` Maryse fined $5,000 for slapping Renee Young - WWE '' .
</item 6>

<item 7>
Maryse Ouellet
On the June 6 episode of SmackDown ! , SmackDown General Manager Vickie Guerrero announced the creation of the WWE Divas Championship , and that same night the
Divas competed in a Golden Dreams match to qualify for the championship match at The Great American Bash , which was won by Natalya . On the July 4 , 2008
episode of SmackDown ! , she competed again in another Golden Dreams match to face Natalya for the championship , however she failed to win . For several weeks
, Maryse competed in six - person tag team matches with Victoria and Natalya against Cherry , Michelle McCool and Maria . She suffered a minor broken nose after
receiving a bulldog from Maria in August 2008 . Divas Champion ( 2008 -- 2010 ) ( edit ) Maryse began a rivalry with Michelle McCool in September 2008 ,
challenging her for the WWE Divas Championship at Unforgiven , and in a rematch the following week on SmackDown , but failed to win on both occasions . On the
September 23 episode of ECW , Maryse defeated McCool in a non-title match .
</item 7>

<item 8>
Maryse Ouellet
On June 4 , at Extreme Rules , Maryse was in Miz 's corner when he won the WWE Intercontinental Championship for the seventh time by defeating Ambrose . In
September , following her pregnancy announcement , Maryse stopped appearing on television . On January 22 , 2018 , in the Raw 25 Years special episode , Maryse
was honored as part of a segment involving women considered legends that contributed to the company 's success , including the Bella Twins , Kelly Kelly ,
Lilian Garcia , Torrie Wilson , Michelle McCool , Terri Runnels , Maria Kanellis and the Hall of Famers Jacqueline and Trish Stratus . Other media ( edit )
Maryse and Miz in July 2016 In April 2007 , she appeared alongside fellow WWE Divas Ashley , Torrie Wilson , Brooke Adams , Layla , and Kelly Kelly in Timbaland
's music video `` Throw It On Me '' featuring The Hives . Ouellet also appeared in the January 2009 issue of Muscle & Fitness , along with Eve Torres and
Michelle McCool . She and John Morrison were interviewed on Eurosport in the same year .
</item 8>

<item 9>
Maryse Ouellet
On the January 23 , 2009 episode of SmackDown , Maryse returned and sat at ringside commentating during a Divas ' tag team match . She returned to in - ring
action on February 20 , teaming with Michelle McCool in a win against Maria and Eve Torres , where she pinned Torres . Maryse wrestling during the WrestleMania
XXV event in April 2009 Maryse made her first appearance on Raw on March 2 , as a commentator for a match involving the WWE Women 's Champion Melina , with
Maryse attacking her after the match . The following week , Maryse made her in - ring debut on Raw in a champion vs champion lumberjill match , which she
defeated Melina . The rivalry extended to a tag team match on SmackDown on March 13 , where Melina and Maria defeated McCool and Maryse . On March 27 episode of
SmackDown , Maryse made her first championship defense , losing by disqualification after the returning Gail Kim attacked Maryse and McCool , and thus retained
the championship .
</item 9>

<item 10>
Maryse Ouellet
On March 8 , Maryse became the co-host of NXT , alongside Matt Striker . As part of NXT Redemption , Maryse was involved in several romantic storylines , most
notably with Yoshi Tatsu , Lucky Cannon , and Hornswoggle . In April , DiBiase made an ultimatum to Maryse for her to choose to continue on the NXT or continue
with him . The following week , Maryse chose to continue appearing on NXT , disbanding their alliance in the process . In August , Maryse underwent surgery for
an abdominal hernia and took time off WWE programming . After two months of inactivity , Maryse was released from her WWE contract on October 28 . Independent
circuit ( 2012 ) ( edit ) On October 5 , 2012 , Maryse appeared at the Family Wrestling Entertainment ( FWE ) event Back 2 Brooklyn , performing live commentary
. She began appearing regularly for FWE , where she commentated during women 's matches .
</item 10>

<item 11>
Maryse Ouellet
The couple announced on September 11th episode of RAW that they are expecting their first child . On March 27 , 2018 , Maryse gave birth to their first child ,
a daughter named Monroe Sky Mizanin . In wrestling ( edit ) Finishing moves French Kiss ( Snap DDT , with theatrics ) French TKO ( Heel kick , to the back of
the opponent 's head ) Signature moves Forward Russian legsweep French Pain ( Camel clutch ) Spinning side slam backbreaker Hair - pull facebuster Leg choke
Modified sleeper hold Running knee strike , to the head of a kneeling opponent Wrestlers managed Sylvain Grenier Ryan O'Reilly Deuce ' n Domino Ted DiBiase The
Miz The Spirit Squad ( Kenny and Mikey ) The Miztourage ( Curtis Axel and Bo Dallas ) Entrance themes `` All Summer Long '' by Adam Salkeld `` Lounge Lizard ''
by Emanuel Kallins and Stephen Teller `` Pourquoi ? '' by Jim Johnston Championships and accomplishments ( edit ) Maryse is a two - time Divas Champion Pro
Wrestling Illustrated Ranked No.
</item 11>

<item 12>
Maryse Ouellet
She is currently inactive due to her maternity leave . After spending years modeling , including winning Miss Hawaiian Tropic Canada in 2003 , Ouellet was hired
by the professional wrestling promotion WWE in August 2006 , after she participated in the WWE Diva Search competition . She spent time in Ohio Valley Wrestling
and Florida Championship Wrestling , WWE 's developmental territories , before being assigned to the SmackDown brand in 2008 . In December 2008 , Maryse won her
first WWE Divas Championship and held it for seven months , which is the third longest reign in the championship 's history . In April 2009 , she was drafted to
the Raw brand , and won the WWE Divas Championship for the second time in February 2010 , making her the first wrestler to have held the championship on more
than one occasion . In mid-2010 , she became the co-host of NXT and the manager of Ted DiBiase , prior to her release from the company in October 2011 . In
April 2016 , she returned to the company and became the manager of her husband The Miz , managing him to three Intercontinental Championship reigns .
</item 12>

<item 13>
Maryse Ouellet
She and John Morrison were interviewed on Eurosport in the same year . She also made a special appearance on Redemption Song , which was hosted by WWE wrestler
Chris Jericho , along with Candice Michelle , Mickie James , and Eve Torres . She has also appeared in several newspaper interviews , including Tokyo Headline ,
and was on the cover of Sessions Magazine in October 2010 . In 2012 , Maryse was featured on the cover of Le Journal de Montréal , and on MDA Show of Strength
with The Miz and other celebrities . In 2015 , Ouellet had roles in Sharknado 3 : Oh Hell No ! and in Santa 's Little Helper , the latter starring Ouellet 's
husband , The Miz . In the same year , she appeared on the E ! reality television series WAGS . In 2016 , it was announced that Maryse would appear as a main
cast member on the sixth season of Total Divas , which prompted her return to WWE . In June 2017 , Maryse along with Miz were cover of the DUB Magazine with a
Jeep car .
</item 13>

<item 14>
Maryse Ouellet
In 2018 , Maryse along with The Miz will star in a reality television series titled Miz & Mrs . Maryse has appeared in four WWE video games . She made her in -
game debut at WWE Smackdown vs. Raw 2010 , later appearing in WWE Smackdown vs. Raw 2011 , WWE ' 12 , and returned in WWE 2K18 . Filmography ( edit ) Film (
edit ) Year Title Role Notes Octobre Pouilleuse Film debut 2015 Sharknado 3 : Oh Hell No !
</item 14>

<item 15>
Maryse Ouellet
Maryse Ouellet - wikipedia Maryse Ouellet Jump to : navigation , search Maryse Ouellet Ouellet in April 2016 Birth name Maryse Ouellet ( 1983 - 01 - 21 )
January 21 , 1983 ( age 35 ) Montréal , Quebec , Canada Residence Austin , Texas , United States Spouse ( s ) The Miz ( m . 2014 ) Children Professional
wrestling career Ring name ( s ) Maryse Billed height 5 ft 8 in ( 1.73 m ) Billed weight 116 lb ( 53 kg ) Billed from Montreal , Quebec , Canada Trained by Al
Snow Dave Finlay Steve Keirn Tom Prichard Ricky Steamboat Debut August 24 , 2006 Maryse Mizanin ( / məˈriːs / ; née Ouellet ; born January 21 , 1983 ) is a
French Canadian professional wrestler , professional wrestling manager , actress , businesswoman and glamour model currently signed to WWE under the ring name
Maryse , performing on the SmackDown brand as the manager of her real - life husband The Miz .
</item 15>

<item 16>
Maryse Ouellet
On September 20 , Miz retained the championship over Ziggler . On October 9 , at No Mercy Miz lost the Intercontinental Championship to Ziggler in a title vs
career match when Maryse was banned from the ringside along with The Spirit Squad ( Kenny and Mikey ) , who was contracted by her to help Miz , ending Miz 's
reign at 188 days . On November 8 episode of SmackDown , Maryse went on to speak in Miz 's name due Miz refuse to speak with Daniel Bryan . At that night ,
Maryse accepted Bryan 's offer to Miz face Ziggler the following week for the Intercontinental Championship in the 900th episode of SmackDown . Later that night
, Bryan would state on Talking Smack that if Ziggler successfully retains his championship , The Miz and Maryse would be traded to Raw for someone else . On
November 15 at the 900th episode of SmackDown , Maryse helped Miz to win the championship for the sixth time and also retain it at Survivor Series against Sami
Zayn .
</item 16>

<item 17>
Maryse Ouellet
On the June 21 episode of Raw , after Ted DiBiase fired Virgil , Maryse became DiBiase 's new personal assistant . At Money in the Bank , on July 18 , Maryse
accompanied DiBiase in his Money in the Bank ladder match for the WWE Championship contract , which she tried to pick the briefcase , but was stopped by John
Morrison . Along with DiBiase , Maryse was announced as a mentor for Brodus Clay for the fourth season of NXT on November 30 . On Raw , on December 13 , Maryse
was involved in a battle royal to determine the winner of the Diva of the Year Slammy Award , but was eliminated by Natalya . Clay traded his mentors , Maryse
and DiBiase , for Alberto Del Rio on the January 25 , 2011 episode of NXT . In late September 2010 , Maryse was involved in an storyline with Goldust , in which
he stole the Million Dollar Championship from DiBiase , and lost a subsequent mixed tag team match against Goldust and Aksana on October 26 .
</item 17>

<item 18>
Maryse Ouellet
She began appearing regularly for FWE , where she commentated during women 's matches . Return to WWE ( edit ) Managing the Miz ( 2016 -- present ) ( edit )
Maryse celebrating along The Miz after winning the Intercontinental Championship at a Raw event in April 2016 On April 4 , 2016 episode of Raw , the episode
after WrestleMania 32 , Maryse returned during a WWE Intercontinental Championship match between the champion Zack Ryder and her husband , The Miz . During the
match , Maryse slapped Ryder 's father , who was in the front row , in order to distract Ryder and allowed Miz to capture the championship for the fifth time ,
thus becoming his manager in the process , where the two then became an on - screen power couple . She formally re-introduced herself three days later on the
April 7 episode of SmackDown before once more helping Miz to retain his championship over Ryder . She then began to cut various promos with Miz as his host
during the `` Miz TV '' segments , while calling themselves the `` It '' Couple .
</item 18>

<item 19>
Maryse Ouellet
Ouellet then started competing in singles and tag team competition , before managing Ted DiBiase , Jr. in December 2007 , and was at ringside when he captured
the FCW Southern Heavyweight Championship . She continued making sporadic appearances in FCW until January 2008 . Early feuds ( 2006 -- 2008 ) ( edit ) On the
September 22 , 2006 episode of SmackDown ! , Ouellet , known as simply Maryse , was shown on the TitanTron welcoming the Montreal viewers in French to the
season premiere of SmackDown ! on the CW Network . Maryse made her first official televised appearance on the May 21 , 2007 episode of Raw to present American
rapper Timbaland 's new music video for the single `` Throw It on Me '' , in which she had appeared . Maryse in 2008 By the time she began appearing regularly
on SmackDown at the beginning of 2008 , she had adopted a snobby attitude and become a villainous character .
</item 19>

<item 20>
Maryse Ouellet
On April 5 , Maryse competed in a 25 - Diva Miss WrestleMania battle royal at WrestleMania XXV , but she was eliminated by Beth Phoenix and the match was won by
Santina Marella ( Santino Marella dressed in drag ) . Maryse made her last appearance on SmackDown on April 24 , retaining her championship against Gail Kim .
As part of the 2009 WWE Draft on April 13 , Maryse was drafted to the Raw brand , and in the process , the Divas Championship became exclusive to Raw . She made
her first appearance as part of the brand on April 27 , teaming with Beth Phoenix , Rosa Mendes , and Jillian Hall in a loss to Santina Marella , Mickie James ,
Brie Bella and Kelly Kelly . Maryse then began feuding with Mickie James after she cost James a number one contender 's battle royal , which was eventually won
by Kelly Kelly , by spraying hairspray in her eyes . The following week , Maryse lost a championship match against Kelly by disqualification , meaning the
championship did not change hands , and won a subsequent rematch by pinfall two weeks later on June 8 .
</item 20>
=== END ITEM id=bfad2ff6803eb996 ===

=== ITEM id=8983a0eaaf3c3eb7 ===
Gold sentences and facts:
Sentence 0: The right-most label conveys the top - level domain ; for example , the domain name www.example.com belongs to the top - level domain com . The hierarchy of domains descends from the right to the left label in the name ; each label to the left specifies a subdivision , or subdomain of the domain to the right . For example : the label example specifies a node example.com as a subdomain of the com domain , and www is a label to create www.example.com , a subdomain of example.com . Each label may contain from 1 to 63 octets . The empty label is reserved for the root node and when fully qualified is expressed as the empty label terminated by a dot . The full domain name may not exceed a total length of 253 ASCII characters in its textual representation . Thus , when using a single character per label , the limit is 127 levels : 127 characters plus 126 dots have a total length of 253 . In practice , some domain registries may have shorter limits . A hostname is a domain name that has at least one associated IP address . For example , the domain names www.example.com and example.com are also hostnames , whereas the com domain is not . However , other top - level domains , particularly country code top - level domains , may indeed have an IP address , and if so , they are also hostnames . Hostnames impose restrictions on the characters allowed in the corresponding domain name . A valid hostname is also a valid domain name , but a valid domain name may not necessarily be valid as a hostname .
  Fact 0.0: The right-most label of a domain name conveys the top-level domain.
  Fact 0.1: In www.example.com, the top-level domain is com.
  Fact 0.2: The hierarchy of domains descends from the right label to the left label in the name.
  Fact 0.3: Each label to the left specifies a subdivision, or subdomain, of the domain to its right.
  Fact 0.4: The label example specifies the node example.com as a subdomain of the com domain.
  Fact 0.5: The label www creates www.example.com, a subdomain of example.com.
  Fact 0.6: Each label may contain from 1 to 63 octets.
  Fact 0.7: The empty label is reserved for the root node.
  Fact 0.8: When fully qualified, the root node is expressed as the empty label terminated by a dot.
  Fact 0.9: The full domain name may not exceed a total length of 253 ASCII characters in its textual representation.
  Fact 0.10: When using a single character per label, the limit is 127 levels.
  Fact 0.11: 127 characters plus 126 dots have a total length of 253.
  Fact 0.12: In practice, some domain registries may have shorter limits.
  Fact 0.13: A hostname is a domain name that has at least one associated IP address.
  Fact 0.14: The domain names www.example.com and example.com are also hostnames.
  Fact 0.15: The com domain is not a hostname.
  Fact 0.16: Other top-level domains, particularly country code top-level domains, may have an IP address.
  Fact 0.17: If another top-level domain has an IP address, it is also a hostname.
  Fact 0.18: Hostnames impose restrictions on the characters allowed in the corresponding domain name.
  Fact 0.19: A valid hostname is also a valid domain name.
  Fact 0.20: A valid domain name may not necessarily be valid as a hostname.

Retrieved items:
<item 1>
Domain name
During the growth of the Internet , it became desirable to create additional generic top - level domains . As of October 2009 , 21 generic top - level domains
and 250 two - letter country - code top - level domains existed . In addition , the ARPA domain serves technical purposes in the infrastructure of the Domain
Name System . During the 32nd International Public ICANN Meeting in Paris in 2008 , ICANN started a new process of TLD naming policy to take a `` significant
step forward on the introduction of new generic top - level domains . '' This program envisions the availability of many new or already proposed domains , as
well as a new application and implementation process . Observers believed that the new rules could result in hundreds of new top - level domains to be
registered . In 2012 , the program commenced , and received 1930 applications . By 2016 , the milestone of 1000 live gTLD was reached . The Internet Assigned
Numbers Authority ( IANA ) maintains an annotated list of top - level domains in the DNS root zone database .
</item 1>

<item 2>
Domain name
Each label is separated by a full stop ( dot ) . ' sos ' is said to be a sub-domain of ' state.oh.us ' , and ' state ' a sub-domain of ' oh.us ' , etc . In
general , subdomains are domains subordinate to their parent domain . An example of very deep levels of subdomain ordering are the IPv6 reverse resolution DNS
zones , e.g. , 1.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.ip6.arpa , which is the reverse DNS resolution domain name for the IP address of
a loopback interface , or the localhost name . Second - level ( or lower - level , depending on the established parent hierarchy ) domain names are often
created based on the name of a company ( e.g. , bbc.co.uk ) , product or service ( e.g. hotmail.com ) . Below these levels , the next domain name component has
been used to designate a particular host server .
</item 2>

<item 3>
Domain name
More correctly , authorized users are known as `` registrants '' or as `` domain holders '' . ICANN publishes the complete list of TLD registries and domain
name registrars . Registrant information associated with domain names is maintained in an online database accessible with the WHOIS protocol . For most of the
250 country code top - level domains ( ccTLDs ) , the domain registries maintain the WHOIS ( Registrant , name servers , expiration dates , etc . ) information
. Some domain name registries , often called network information centers ( NIC ) , also function as registrars to end - users . The major generic top - level
domain registries , such as for the com , net , org , info domains and others , use a registry - registrar model consisting of hundreds of domain name
registrars ( see lists at ICANN or VeriSign ) . In this method of management , the registry only manages the domain name database and the relationship with the
registrars . The registrants ( users of a domain name ) are customers of the registrar , in some cases through additional layers of resellers .
</item 3>

<item 4>
Domain name
example TLD . Domain names used in works of fiction have often been registered in the DNS , either by their creators or by cybersquatters attempting to profit
from it . This phenomenon prompted NBC to purchase the domain name Hornymanatee.com after talk - show host Conan O'Brien spoke the name while ad - libbing on
his show . O'Brien subsequently created a website based on the concept and used it as a running gag on the show . See also Domain hack Domain hijacking Domain
name warehousing Domain registration Domain tasting Domain transfer Domaining Geodomain List of Internet top - level domains Reverse domain name hijacking
Reverse domain name notation References Jump up ^ ANI ( 2017 - 07 - 27 ) . `` Internet grows , 330.6 mil domain name registrations in Q1 : VeriSign '' .
Business Standard India . Retrieved 2017 - 07 - 28 . Jump up ^ `` RFC 4034 - Resource Records for the DNS Security Extensions '' . ietf.org . Jump up ^ RFC 3467
, Role of the Domain Name System ( DNS ) , J.C.
</item 4>

<item 5>
Domain name
Hostnames impose restrictions on the characters allowed in the corresponding domain name . A valid hostname is also a valid domain name , but a valid domain
name may not necessarily be valid as a hostname . Top - level domains The top - level domains ( TLDs ) such as com , net and org are the highest level of domain
names of the Internet . Top - level domains form the DNS root zone of the hierarchical Domain Name System . Every domain name ends with a top - level domain
label . When the Domain Name System was devised in the 1980s , the domain name space was divided into two main groups of domains . The country code top - level
domains ( ccTLD ) were primarily based on the two - character territory codes of ISO - 3166 country abbreviations . In addition , a group of seven generic top -
level domains ( gTLD ) was implemented which represented a set of categories of names and multi-organizations . These were the domains gov , edu , com , mil ,
org , net , and int . During the growth of the Internet , it became desirable to create additional generic top - level domains .
</item 5>

<item 6>
Domain name
Domain name - wikipedia Domain name Jump to : navigation , search This article is about domain names in the Internet . For other uses , see Domain . The
hierarchy of labels in a fully qualified domain name . A domain name is an identification string that defines a realm of administrative autonomy , authority or
control within the Internet . Domain names are formed by the rules and procedures of the Domain Name System ( DNS ) . Any name registered in the DNS is a domain
name . Domain names are used in various networking contexts and for application - specific naming and addressing purposes . In general , a domain name
represents an Internet Protocol ( IP ) resource , such as a personal computer used to access the Internet , a server computer hosting a web site , or the web
site itself or any other service communicated via the Internet . In 2017 , 330.6 million domain names had been registered . Domain names are organized in
subordinate levels ( subdomains ) of the DNS root domain , which is nameless .
</item 6>

<item 7>
Domain name
Below these levels , the next domain name component has been used to designate a particular host server . Therefore , ftp.example.com might be an FTP server ,
www.example.com would be a World Wide Web server , and mail.example.com could be an email server , each intended to perform only the implied function . Modern
technology allows multiple physical servers with either different ( cf . load balancing ) or even identical addresses ( cf . anycast ) to serve a single
hostname or domain name , or multiple domain names to be served by a single computer . The latter is very popular in Web hosting service centers , where service
providers host the websites of many organizations on just a few servers . The hierarchical DNS labels or components of domain names are separated in a fully
qualified name by the full stop ( dot , . ) . Internationalized domain names Main article : Internationalized domain name The character set allowed in the
Domain Name System is based on ASCII and does not allow the representation of names and words of many languages in their native scripts or alphabets . ICANN
approved the Internationalized domain name ( IDNA ) system , which maps Unicode strings used in application user interfaces into the valid DNS character set by
an encoding called Punycode .
</item 7>

<item 8>
Domain name
Use in web site hosting The domain name is a component of a uniform resource locator ( URL ) used to access web sites , for example : URL :
http://www.example.net/index.html Top - level domain : net Second - level domain : example Host name : www A domain name may point to multiple IP addresses to
provide server redundancy for the services offered , a feature that is used to manage the traffic of large , popular web sites . Web hosting services , on the
other hand , run servers that are typically assigned only one or a few addresses while serving websites for many domains , a technique referred to as virtual
web hosting . Such IP address overloading requires that each request identifies the domain name being referenced , for instance by using the HTTP request header
field Host : , or Server Name Indication . Abuse and regulation Critics often claim abuse of administrative power over domain names . Particularly noteworthy
was the VeriSign Site Finder system which redirected all unregistered . com and . net domains to a VeriSign webpage .
</item 8>

<item 9>
Domain name
Host names appear as a component in Uniform Resource Locators ( URLs ) for Internet resources such as web sites ( e.g. , en.wikipedia.org ) . Domain names are
also used as simple identification labels to indicate ownership or control of a resource . Such examples are the realm identifiers used in the Session
Initiation Protocol ( SIP ) , the Domain Keys used to verify DNS domains in e-mail systems , and in many other Uniform Resource Identifiers ( URIs ) . An
important function of domain names is to provide easily recognizable and memorizable names to numerically addressed Internet resources . This abstraction allows
any resource to be moved to a different physical location in the address topology of the network , globally or locally in an intranet . Such a move usually
requires changing the IP address of a resource and the corresponding translation of this IP address to and from its domain name . Domain names are used to
establish a unique identity . Organizations can choose a domain name that corresponds to their name , helping Internet users to reach them easily . A generic
domain is a name that defines a general category , rather than a specific or personal instance , for example , the name of an industry , rather than a company
name .
</item 9>

<item 10>
Domain name
Labels are always separated by the full stop ( period ) character in the textual name representation . Business models Domain names are often seen in analogy to
real estate in that domain names are foundations on which a website can be built , and the highest quality domain names , like sought - after real estate , tend
to carry significant value , usually due to their online brand - building potential , use in advertising , search engine optimization , and many other criteria
. A few companies have offered low - cost , below - cost or even free domain registration with a variety of models adopted to recoup the costs to the provider .
These usually require that domains be hosted on their website within a framework or portal that includes advertising wrapped around the domain holder 's content
, revenue from which allows the provider to recoup the costs . Domain registrations were free of charge when the DNS was new . A domain holder may provide
infinite number of subdomains in their domain . For example , the owner of example.org could provide subdomains such as foo.example.org and foo.bar.example.org
to interested parties . Many desirable domain names are already assigned and users must search for other acceptable names , using Web - based search features ,
or WHOIS and dig operating system tools .
</item 10>

<item 11>
Domain name
Name servers . Most registrars provide two or more name servers as part of the registration service . However , a registrant may specify its own authoritative
name servers to host a domain 's resource records . The registrar 's policies govern the number of servers and the type of server information required . Some
providers require a hostname and the corresponding IP address or just the hostname , which must be resolvable either in the new domain , or exist elsewhere .
Based on traditional requirements ( RFC 1034 ) , typically a minimum of two servers is required . Domain names may be formed from the set of alphanumeric ASCII
characters ( a-z , A-Z , 0 - 9 ) , but characters are case - insensitive . In addition the hyphen ( U + 002D ) is permitted if it is surrounded by characters ,
digits or hyphens , although it is not to start or end a label . Labels are always separated by the full stop ( period ) character in the textual name
representation .
</item 11>

<item 12>
Domain name
For special purposes , such as network testing , documentation , and other applications , IANA also reserves a set of special - use domain names . This list
contains domain names such as example , local , localhost , and test . Other top - level domain names containing trade marks are registered for corporate use .
Cases include brands such as BMW , Google , and Canon . Second - level and lower level domains Below the top - level domains in the domain name hierarchy are
the second - level domain ( SLD ) names . These are the names directly to the left of . com , . net , and the other top - level domains . As an example , in the
domain example.co.uk , co is the second - level domain . Next are third - level domains , which are written immediately to the left of a second - level domain .
There can be fourth - and fifth - level domains , and so on , with virtually no limitation . An example of an operational domain name with four levels of domain
labels is sos.state.oh.us . Each label is separated by a full stop ( dot ) . '
</item 12>

<item 13>
Domain name
Contents ( hide ) 1 Purpose 2 History 3 Domain name space 3.1 Domain name syntax 3.2 Top - level domains 3.3 Second - level and lower level domains 3.4
Internationalized domain names 4 Domain name registration 4.1 History 4.2 Administration 4.3 Technical requirements and process 4.4 Business models 5 Resale of
domain names 6 Domain name confusion 7 Use in web site hosting 8 Abuse and regulation 8.1 Truth in Domain Names Act 8.2 Seizures 8.3 Suspensions 9 Fictitious
domain name 10 See also 11 References 12 External links Purpose Domain names serve to identify Internet resources , such as computers , networks , and services
, with a text - based label that is easier to memorize than the numerical addresses used in the Internet protocols . A domain name may represent entire
collections of such resources or individual instances . Individual Internet host computers use domain names as host identifiers , also called host names . The
term host name is also used for the leaf labels in the domain name system , usually without further subordinate domain name space .
</item 13>

<item 14>
Domain name
External links Wikimedia Commons has media related to Domain name system . ( domain bias in web search ) a research by microsoft Domain Names at Curlie ( based
on DMOZ ) Icann New gTLD Program Factsheet - October 2009 ( PDF ) IANA Two letter Country Code TLD ICANN - Internet Corporation for Assigned Names and Numbers
Internic.net , public information regarding Internet domain name registration services Internet Domain Names : Background and Policy Issues Congressional
Research Service RFC 1034 , Domain Names -- Concepts and Facilities , an Internet Protocol Standard RFC 1035 , Domain Names -- Implementation and Specification
, an Internet Protocol Standard UDRP , Uniform Domain - Name Dispute - Resolution Policy Special use domain names ( hide ) Website management Concepts
Overselling Web document Web content Web content lifecycle Web hosting service Web server Webmaster Website governance Web hosting control panels ( comparison )
AlternC cPanel DirectAdmin Domain Technologie Control GNUPanel H - Sphere i - MSCP InterWorx ISPConfig Kloxo Plesk Usermin Webmin Top - level domain registries
Afilias CentralNic CIRA Donuts Neustar OVH Public Interest Registry Uniregistry Verisign Domain name managers and registrars AusRegistry CZ.
</item 14>

<item 15>
Domain name
The first - level set of domain names are the top - level domains ( TLDs ) , including the generic top - level domains ( gTLDs ) , such as the prominent domains
com , info , net , edu , and org , and the country code top - level domains ( ccTLDs ) . Below these top - level domains in the DNS hierarchy are the second -
level and third - level domain names that are typically open for reservation by end - users who wish to connect local area networks to the Internet , create
other publicly accessible Internet resources or run web sites . The registration of these domain names is usually administered by domain name registrars who
sell their services to the public . A fully qualified domain name ( FQDN ) is a domain name that is completely specified with all labels in the hierarchy of the
DNS , having no parts omitted . Labels in the Domain Name System are case - insensitive , and may therefore be written in any desired capitalization method ,
but most commonly domain names are written in lowercase in technical contexts .
</item 15>

<item 16>
Domain name
Many registrars have implemented domain name suggestion tools which search domain name databases and suggest available alternative domain names related to
keywords provided by the user . Resale of domain names Main article : List of most expensive domain names The business of resale of registered domain names is
known as the domain aftermarket . Various factors influence the perceived value or market value of a domain name . Most of the high - prize domain sales are
carried out privately . Domain name confusion Intercapping is often used to emphasize the meaning of a domain name . However , DNS names are not case -
sensitive , and some names may be misinterpreted in certain uses of capitalization . For example : Who Represents , a database of artists and agents , chose
whorepresents.com , which can be misread as whore presents . Similarly , a therapists ' network is named therapistfinder.com . In such situations , the proper
meaning may be clarified by use of hyphens in the domain name . For instance , Experts Exchange , a programmers ' discussion site , for a long time used
expertsexchange.com , but ultimately changed the name to experts-exchange.com .
</item 16>

<item 17>
Domain name
Seizures Seizure notices absolutepoker.com channelsurfing.net libertyreserve.com In the early 21st century , the US Department of Justice ( DOJ ) pursued the
seizure of domain names , based on the legal theory that domain names constitute property used to engage in criminal activity , and thus are subject to
forfeiture . For example , in the seizure of the domain name of a gambling website , the DOJ referenced 18 U.S.C. § 981 and 18 U.S.C. § 1955 ( d ). ( 1 ) In
2013 the US government seized Liberty Reserve , citing 18 U.S.C. § 982 ( a ) ( 1 ) . The U.S. Congress passed the Combating Online Infringement and Counterfeits
Act in 2010 . Consumer Electronics Association vice president Michael Petricone was worried that seizure was a blunt instrument that could harm legitimate
businesses .
</item 17>

<item 18>
Domain name
Domain name space Today , the Internet Corporation for Assigned Names and Numbers ( ICANN ) manages the top - level development and architecture of the Internet
domain name space . It authorizes domain name registrars , through which domain names may be registered and reassigned . The hierarchical domain name system ,
organized into zones , each served by domain name servers . The domain name space consists of a tree of domain names . Each node in the tree holds information
associated with the domain name . The tree sub-divides into zones beginning at the DNS root zone . Domain name syntax A domain name consists of one or more
parts , technically called labels , that are conventionally concatenated , and delimited by dots , such as example.com . The right-most label conveys the top -
level domain ; for example , the domain name www.example.com belongs to the top - level domain com . The hierarchy of domains descends from the right to the
left label in the name ; each label to the left specifies a subdivision , or subdomain of the domain to the right .
</item 18>

<item 19>
Domain name
Some examples of generic names are books.com , music.com , and travel.info . Companies have created brands based on generic names , and such generic domain
names may be valuable . Domain names are often simply referred to as domains and domain name registrants are frequently referred to as domain owners , although
domain name registration with a registrar does not confer any legal ownership of the domain name , only an exclusive right of use for a particular duration of
time . The use of domain names in commerce may subject them to trademark law . History The practice of using a simple memorable abstraction of a host 's
numerical address on a computer network dates back to the ARPANET era , before the advent of today 's commercial Internet . In the early network , each computer
on the network retrieved the hosts file ( host. txt ) from a computer at SRI ( now SRI International ) , which mapped computer host names to numerical addresses
. The rapid growth of the network made it impossible to maintain a centrally organized hostname registry and in 1983 the Domain Name System was introduced on
the ARPANET and published by the Internet Engineering Task Force as RFC 882 and RFC 883 .
</item 19>

<item 20>
Domain name
For example : the label example specifies a node example.com as a subdomain of the com domain , and www is a label to create www.example.com , a subdomain of
example.com . Each label may contain from 1 to 63 octets . The empty label is reserved for the root node and when fully qualified is expressed as the empty
label terminated by a dot . The full domain name may not exceed a total length of 253 ASCII characters in its textual representation . Thus , when using a
single character per label , the limit is 127 levels : 127 characters plus 126 dots have a total length of 253 . In practice , some domain registries may have
shorter limits . A hostname is a domain name that has at least one associated IP address . For example , the domain names www.example.com and example.com are
also hostnames , whereas the com domain is not . However , other top - level domains , particularly country code top - level domains , may indeed have an IP
address , and if so , they are also hostnames . Hostnames impose restrictions on the characters allowed in the corresponding domain name .
</item 20>
=== END ITEM id=8983a0eaaf3c3eb7 ===

=== ITEM id=880255cd7a006f7d ===
Gold sentences and facts:
Sentence 0: The park lies in the north - east of South Africa , in the eastern parts of Limpopo and Mpumalanga provinces . Phalaborwa , Limpopo is the only town in South Africa that borders the Kruger National Park . It is one of the largest national parks in the world , with an area of 19,485 square kilometres ( 7,523 sq mi ) . The park is approximately 360 kilometres ( 220 mi ) long , and has an average width of 65 kilometres ( 40 mi ) . At its widest point , the park is 90 kilometres ( 56 mi ) wide from east to west .
  Fact 0.0: The Kruger National Park lies in the north-east of South Africa.
  Fact 0.1: The Kruger National Park lies in the eastern parts of Limpopo and Mpumalanga provinces.
  Fact 0.2: Phalaborwa, Limpopo is the only town in South Africa that borders the Kruger National Park.
  Fact 0.3: The Kruger National Park is one of the largest national parks in the world.
  Fact 0.4: The Kruger National Park has an area of 19,485 square kilometres (7,523 sq mi).
  Fact 0.5: The Kruger National Park is approximately 360 kilometres (220 mi) long.
  Fact 0.6: The Kruger National Park has an average width of 65 kilometres (40 mi).
  Fact 0.7: At its widest point, the Kruger National Park is 90 kilometres (56 mi) wide from east to west.
Sentence 1: Kruger National Park is one of the largest game reserves in Africa . It covers an area of 19,485 square kilometres ( 7,523 sq mi ) in the provinces of Limpopo and Mpumalanga in northeastern South Africa , and extends 360 kilometres ( 220 mi ) from north to south and 65 kilometres ( 40 mi ) from east to west . The administrative headquarters are in Skukuza . Areas of the park were first protected by the government of the South African Republic in 1898 , and it became South Africa 's first national park in 1926 .
  Fact 1.0: Kruger National Park is one of the largest game reserves in Africa.
  Fact 1.1: Kruger National Park covers an area of 19,485 square kilometres (7,523 sq mi).
  Fact 1.2: Kruger National Park is in the provinces of Limpopo and Mpumalanga.
  Fact 1.3: Kruger National Park is in northeastern South Africa.
  Fact 1.4: Kruger National Park extends 360 kilometres (220 mi) from north to south.
  Fact 1.5: Kruger National Park extends 65 kilometres (40 mi) from east to west.
  Fact 1.6: The administrative headquarters of Kruger National Park are in Skukuza.
  Fact 1.7: Areas of Kruger National Park were first protected by the government of the South African Republic in 1898.
  Fact 1.8: Kruger National Park became South Africa's first national park in 1926.
Sentence 2: Kruger National reserve IUCN category II ( national park ) Burchell 's zebra in a Kruger landscape Location of the park ( red area ) in South Africa Location Limpopo and Mpumalanga provinces , South Africa Nearest city Nelspruit ( southern ) Phalaborwa ( central ) Coordinates 24 ° 0 ′ 41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Coordinates : 24 ° 0 ′ 41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Area 19,485 km ( 7,523 sq mi ) Established 31 May 1926 ( 1898 ) Visitors 1,336,981 ( in 2004 ) Governing body South African National Parks www.sanparks.org/parks/kruger/
  Fact 2.0: Kruger National Reserve is IUCN category II (national park).
  Fact 2.1: Kruger National Reserve is located in Limpopo and Mpumalanga provinces, South Africa.
  Fact 2.2: The nearest city to Kruger National Reserve is Nelspruit (southern).
  Fact 2.3: The nearest city to Kruger National Reserve is Phalaborwa (central).
  Fact 2.4: Kruger National Reserve has coordinates 24°0′41''S 31°29′7''E / 24.01139°S 31.48528°E.
  Fact 2.5: Kruger National Reserve has an area of 19,485 km (7,523 sq mi).
  Fact 2.6: The infobox lists Kruger National Reserve as established on 31 May 1926, with 1898 given in parentheses.
  Fact 2.7: Kruger National Reserve had 1,336,981 visitors in 2004.
  Fact 2.8: Kruger National Reserve is governed by South African National Parks.
  Fact 2.9: The website for Kruger National Reserve is www.sanparks.org/parks/kruger/.

Retrieved items:
<item 1>
Kruger National Park
That motion , introduced together with another Volksraad member by the name of R.K. Loveday , and accepted for discussion in September 1895 by a majority of one
vote , resulted in the proclamation by Paul Kruger , president of the Transvaal Republic ( South African Republic ) , on 26 March 1898 , of a `` Government
Wildlife Park . '' This park would later be known as the Sabi Game Reserve . The park was initially created to control hunting and protect the diminished number
of animals in the park . James Stevenson - Hamilton became the first warden of the reserve in 1902 . The reserve was located in the southern one - third of the
modern park . Shingwedzi Reserve , named after the Shingwedzi River and now in northern Kruger National Park , was proclaimed in 1903 . During the following
decades all the native tribes were removed from the reserve and during the 1960s the last were removed at Makuleke in the Pafuri triangle . In 1926 , Sabie Game
Reserve , the adjacent Shingwedzi Game Reserve , and farms were combined to create Kruger National Park .
</item 1>

<item 2>
Kruger National Park’s gates include Phabeni, Paul Kruger, Orpen, Phalaborwa, Punda Maria and Pafuri, accessible via regional roads. The park offers nine
wilderness trails; some involve overnight stays over several days in largely untouched areas. Trails are not fixed, so walkers follow animal paths or find their
own routes through the bush.
</item 2>

<item 3>
Kruger National Park
1946 -- 1994 ( edit ) Plaque in the park . Now and then people do get killed , however , this is extremely rare . Stevenson - Hamilton was replaced by Colonel
J.A.B. Sandenbergh of the South African Air Force . During 1959 , work commenced to completely fence the park boundaries . Work started on the southern boundary
along the Crocodile River and in 1960 the western and northern boundaries were fenced , followed by the eastern boundary with Mozambique . The purpose of the
fence was to curb the spread of diseases , facilitate border patrolling and inhibit the movement of poachers . The Makuleke area in the northern part of the
park was forcibly taken from the Makuleke people by the government in 1969 and about 1500 of them were relocated to land to the south so that their original
tribal areas could be integrated into the greater Kruger National Park . 1994 -- present ( edit ) In 1996 the Makuleke tribe submitted a land claim for 19,842
hectares ( 198.42 km ) in the northern part of the Kruger National Park .
</item 3>

<item 4>
Kruger National Park is part of the Kruger to Canyons Biosphere, designated by UNESCO as an International Man and Biosphere Reserve. Nine main gates provide
access to its camps. The article outlines the park’s history from before 1898 to the present, its location and geography, climate, and flora and fauna,
including several vegetation types.
</item 4>

<item 5>
Kruger National Park
Kruger National Park - Wikipedia Kruger National Park Jump to : navigation , search Kruger National reserve IUCN category II ( national park ) Burchell 's zebra
in a Kruger landscape Location of the park ( red area ) in South Africa Location Limpopo and Mpumalanga provinces , South Africa Nearest city Nelspruit (
southern ) Phalaborwa ( central ) Coordinates 24 ° 0 ′ 41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Coordinates : 24 ° 0 ′
41 '' S 31 ° 29 ′ 7 '' E ﻿ / ﻿ 24.01139 ° S 31.48528 ° E ﻿ / - 24.01139 ; 31.48528 Area 19,485 km ( 7,523 sq mi ) Established 31 May 1926 ( 1898 ) Visitors
1,336,981 ( in 2004 ) Governing body South African National Parks www.sanparks.
</item 5>

<item 6>
Kruger National Park is served by nearby communities including Hazyview, Hoedspruit, Nelspruit and Phalaborwa. It offers 21 rest camps, two private lodge
concessions run through partnerships with communities, and 15 designated private safari lodges. Camping is popular as an affordable option open to all visitors
without special permission. Facilities include numerous main and bushveld camps, rustic and tented camps, and private lodges such as Singita Lebombo, Jock
</item 6>

<item 7>
Kruger National Park and the Lowveld have a subtropical climate, with hot, humid summers and a rainy season from September to May. September and October are
typically driest, with rain arriving late in October. The dry winter is popular for milder days, lower malaria risk, and better wildlife viewing: sparse
vegetation and animals gathering at waterholes. The park has four main vegetation zones; thorn trees and red bush-willow veld occur south of the Olifants River,
from
</item 7>

<item 8>
The fragment lists references on Kruger National Park camping, rest areas, accommodation, and changing eateries, plus links to official information, webcams,
maps, and related South African parks. It identifies Kruger as an IUCN Category II national park and a protected area established in 1926.
</item 8>

<item 9>
Kruger National Park
fin24.com/Companies/TravelAndLeisure/Kruger-Park-closes-as-eateries-move-in-20131216 External links ( edit ) Find more aboutKruger National Parkat Wikipedia 's
sister projects Media from Wikimedia Commons Travel guide from Wikivoyage Map all coordinates using : OpenStreetMap Google Maps Download coordinates as : KML
GPX Kruger National Park official website Webcams in the Kruger National parks of South Africa Addo Elephant Agulhas ǀAi - ǀAis / Richtersveld Augrabies
Bontebok Camdeboo Garden Route Golden Gate Highlands Karoo Kgalagadi Kruger Mapungubwe Marakele Mokala Mountain Zebra Namaqua Table Mountain Tankwa Karoo
Tsitsikamma West Coast VIAF : 151887382 ISNI : 0000 0001 2186 0681 GND : 4098727 - 9 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Kruger_National_Park&oldid=837962811 '' Categories : IUCN Category II Protected areas established in 1926 Kruger
National Park National parks of South
</item 9>

<item 10>
Kruger National Park
and min . temperatures in ° F Precipitation totals in inches The climate of the Kruger National Park and Lowveld is subtropical . Summer days are humid and hot
. The rainy season is from September until May . The Kruger National Park website lists September and October as the driest periods , culminating in rains late
in October . The dry winter season is the ideal time to visit this region for various reasons . There is less chance of contracting malaria and the days are
milder . Viewing wildlife is more rewarding as the vegetation is more sparse and animals are drawn to the waterholes to drink every morning and evening . Flora
and Fauna ( edit ) Vegetation ( edit ) Plants life in the park consists of four main areas : Natural landscape for much of the Park Thorn trees and red bush -
willow veld ( edit ) This area lies between the western boundary and roughly the centre of the park south of the Olifants River .
</item 10>

<item 11>
Kruger National Park is a South African national park and IUCN Category II protected area, established in 1926. It spans Limpopo and Mpumalanga and is
associated with Paul Kruger. The page also includes categories and metadata concerning border barriers, coordinates, external links, language editions, and
authority identifiers.
</item 11>

<item 12>
Kruger National Park, in South Africa’s Limpopo and Mpumalanga provinces, covers 19,485 km² and is managed by South African National Parks. Proclaimed a
wildlife sanctuary by President Paul Kruger in 1898 in an area inhabited by Tsonga people, it became a national park in 1926. The park protects diverse
wildlife, including mammals, birds, reptiles, amphibians and fish. It recorded about 1.34 million visitors in 2004
</item 12>

<item 13>
Kruger National Park
The land was given back to the Makuleke people , however , they chose not to resettle on the land but to engage with the private sector to invest in tourism ,
thus resulting in the building of several game lodges . In the late 1990s , the fences between the Kruger Park and Klaserie Game Reserve , Olifants Game Reserve
and Balule Game Reserve were dropped and incorporated into the Greater Kruger Park with 40 000 hectares added to the Reserve . In 2002 , Kruger National Park ,
Gonarezhou National Park in Zimbabwe , and Limpopo National Park in Mozambique were incorporated into a peace park , the Great Limpopo Transfrontier Park .
Location and geography ( edit ) Geography of the Kruger National Park Olifants River Luvuvhu and Limpopo rivers at Crookes Corner in Pafuri triangle The park
lies in the north - east of South Africa , in the eastern parts of Limpopo and Mpumalanga provinces . Phalaborwa , Limpopo is the only town in South Africa that
borders the Kruger National Park .
</item 13>

<item 14>
Kruger National Park, governed by South African National Parks, covers 19,485 km² in northeastern South Africa’s Limpopo and Mpumalanga provinces, stretching
360 km north–south and 65 km east–west. Headquartered at Skukuza, it was first protected in 1898 and became South Africa’s first national park in 1926. It
borders Zimbabwe and Mozambique and forms part of the Great Limpopo Transfrontier Park. Nearby reserve fences
</item 14>

<item 15>
Kruger National Park, managed by SANParks in Limpopo and Mpumalanga, covers 19,485 km² along Mozambique and Zimbabwe. Protected from 1898 and established in
1926, it features varied ecosystems, 147 large-mammal species, 517 bird species and the Big Five. Hot, rainy summers contrast with dry winters that favor
wildlife viewing. Nine gates serve camps, lodges and wilderness trails. The park’s history includes forced Makuleke
</item 15>

<item 16>
Kruger National Park
981 ( in 2004 ) Governing body South African National Parks www.sanparks.org/parks/kruger/ Kruger National Park is one of the largest game reserves in Africa .
It covers an area of 19,485 square kilometres ( 7,523 sq mi ) in the provinces of Limpopo and Mpumalanga in northeastern South Africa , and extends 360
kilometres ( 220 mi ) from north to south and 65 kilometres ( 40 mi ) from east to west . The administrative headquarters are in Skukuza . Areas of the park
were first protected by the government of the South African Republic in 1898 , and it became South Africa 's first national park in 1926 . To the west and south
of the Kruger National Park are the two South African provinces of Limpopo and Mpumalanga . In the north is Zimbabwe , and to the east is Mozambique . It is now
part of the Great Limpopo Transfrontier Park , a peace park that links Kruger National Park with the Gonarezhou National Park in Zimbabwe , and with the Limpopo
National Park in Mozambique .
</item 16>

<item 17>
Kruger National Park
It is one of the largest national parks in the world , with an area of 19,485 square kilometres ( 7,523 sq mi ) . The park is approximately 360 kilometres ( 220
mi ) long , and has an average width of 65 kilometres ( 40 mi ) . At its widest point , the park is 90 kilometres ( 56 mi ) wide from east to west . To the
north and south of the park two rivers , the Limpopo and the Crocodile respectively , act as its natural boundaries . To the east the Lebombo Mountains separate
it from Mozambique . Its western boundary runs parallel with this range , roughly 65 kilometres ( 40 mi ) distant . The park varies in altitude between 200
metres ( 660 ft ) in the east and 840 metres ( 2,760 ft ) in the south - west near Berg - en - Dal . The highest point in the park is here , a hill called
Khandzalive . Several rivers run through the park from west to east , including the Sabie , Olifants , Crocodile , Letaba , Luvuvhu and Limpopo Rivers .
</item 17>

<item 18>
Kruger National Park covers 19,485 km² and stretches about 360 km north–south, averaging 65 km wide and reaching 90 km at its widest. The Limpopo and Crocodile
Rivers form its northern and southern boundaries; the Lebombo Mountains mark the eastern edge beside Mozambique. Elevation ranges from 200 m in the east to 840
m near Berg-en-Dal, where Khandzalive is the park’s highest point. Major west-to-east rivers
</item 18>

<item 19>
Kruger National Park
The park is part of the Kruger to Canyons Biosphere an area designated by the United Nations Educational , Scientific and Cultural Organization ( UNESCO ) as an
International Man and Biosphere Reserve ( the `` Biosphere '' ) . The park has nine main gates allowing entrance to the different camps . Contents ( hide ) 1
History 1.1 Pre-Reserve ( -- 1898 ) 1.2 Sabi Game Reserve ( 1898 -- 1926 ) 1.3 Kruger National Park ( 1926 -- 1946 ) 1.4 1946 -- 1994 1.5 1994 -- present 2
Location and geography 3 Climate 4 Flora and fauna 4.1 Vegetation 4.1. 1 Thorn trees and red bush - willow veld 4.1. 2 Knob - thorn and marula veld 4.1. 3 Red
bush - willow and mopane veld 4.1.
</item 19>

<item 20>
Kruger National Park
3 Red bush - willow and mopane veld 4.1. 4 Shrub mopane veld 4.2 Birds 4.3 Mammals 4.4 Reptiles 4.5 Amphibians and fish 5 Anti-poaching measures 5.1 Poachers
5.2 Rhino horn 5.3 Ivory stocks 5.4 Other 6 Accommodation and facilities 6.1 Rest camps 6.2 Designated private lodges 6.3 Bushveld camps 6.4 Restaurants 7 Gates
to the Kruger Park 8 Wilderness trails 9 Gallery 10 See also 11 References 12 External links History ( edit ) Main article : History of the Kruger National Park
Pre-reserve ( -- 1898 ) ( edit ) The area that the park covers today was part of the last wild frontier in the eastern half of Transvaal before the Second Anglo
- Boer War . Paul Kruger , President of the Republic of South Africa at the time , proclaimed the area , which was inhabited by the Tsonga people , a sanctuary
for the protection of its wildlife .
</item 20>
=== END ITEM id=880255cd7a006f7d ===
