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

=== ITEM id=86abfd9f39e89612 ===
Gold sentences and facts:
Sentence 0: Tracy McConnell , better known as `` The Mother '' , is the title character from the CBS television sitcom How I Met Your Mother . The show , narrated by Future Ted , tells the story of how Ted Mosby met The Mother . Tracy McConnell appears in 8 episodes from `` Lucky Penny '' to `` The Time Travelers '' as an unseen character ; she was first seen fully in `` Something New '' and was promoted to a main character in season 9 . The Mother is played by Cristin Milioti .
  Fact 0.0: Tracy McConnell is better known as 'The Mother'.
  Fact 0.1: Tracy McConnell is the title character from the CBS television sitcom How I Met Your Mother.
  Fact 0.2: The sitcom is narrated by Future Ted.
  Fact 0.3: The sitcom tells the story of how Ted Mosby met The Mother.
  Fact 0.4: Tracy McConnell appears in 8 episodes.
  Fact 0.5: Tracy McConnell's episodes run from 'Lucky Penny' to 'The Time Travelers'.
  Fact 0.6: Tracy McConnell appears as an unseen character in those episodes.
  Fact 0.7: Tracy McConnell was first seen fully in 'Something New'.
  Fact 0.8: Tracy McConnell was promoted to a main character in season 9.
  Fact 0.9: The Mother is played by Cristin Milioti.

Retrieved items:
<item 1>
The Mother (How I Met Your Mother)
Character history ( edit ) The Mother was born on September 19 , 1984 . The Mother , joined by her roommate Kelly awaits the arrival of her boyfriend Max only
to receive a call informing her of his death . After the funeral service , she returns to the apartment to open Max 's last gift to her -- a ukulele . The
Mother spends the next few years grieving the passing of the man she believes was her one true love . In `` Wait for It '' , it is revealed that the short story
of how they met involved her yellow umbrella . In `` No Tomorrow '' , Ted finds the umbrella at a club and takes it home after attending a St. Patrick 's Day
party which she also attended , as it had been two and a half years since the death of Max , her late boyfriend . She is still grieving , but her roommate Kelly
encourages her to go out and date again , bringing her to the same bar where Ted and Barney are celebrating . The two women run into Mitch , her old orchestra
instructor ; The Mother offers to give Mitch her cello for his work at a school and they head to her apartment .
</item 1>

<item 2>
The Mother (How I Met Your Mother)
https://twitter.com/CarterBays/status/452299544995184640 Jump up ^ James , Lauren ( April 5 , 2014 ) . `` ' How I Met Your Mother ' May Get Alternate Ending
After Petition , Says Carter Bays '' . Contact Music . Retrieved July 7 , 2014 . Jump up ^ Kreps , Daniel ( September 6 , 2014 ) . `` Watch the Happier ' How I
Met Your Mother ' Alternate Ending '' . Rolling Stone . Retrieved November 16 , 2014 .
</item 2>

<item 3>
The Mother (How I Met Your Mother)
A petition was started , aiming to rewrite and reshoot the finale . The petition has over 20,000 signatures and considerable online news coverage . On April 5 ,
2014 , Carter Bays announced on Twitter that an alternate ending would be included on the Season 9 DVD . No new material was shot for this scene . In the
alternate ending , the mother is still living when Ted is telling the story in 2030 . Notes ( edit ) Jump up ^ The Mother celebrates her 21st birthday on the
day that `` Pilot '' is set . The pilot is set on September 19 , 2005 . References ( edit ) ^ Jump up to : Debnath , Neela ( 7 September 2014 ) . `` How I Met
Your Mother alternative finale leaks online ahead of DVD release '' . The Independent . Retrieved 15 February 2015 . Jump up ^ Kreps , Daniel ( September 6 ,
2014 ) . `` Watch the Happier ' How I Met Your Mother ' Alternate Ending '' . Rolling Stone .
</item 3>

<item 4>
The Mother (How I Met Your Mother)
She declines Louis ' proposal and leaves his cottage , going to check in at Farhampton Inn . On her room 's balcony , she plays the ukulele and sings `` La Vie
en Rose '' . Ted hears her singing from his room next door . In `` Gary Blauman '' , Ted and the Mother are on their first date . Ted picks her up at her New
York City apartment and they proceed to walk to a Scottish - Mexican fusion restaurant for dinner . On the way there , Ted is telling her a story when they
nearly have a run - in with Louis . She says that she is in the `` weirdest place on earth '' right now and that it is too soon for her to be dating . Ted walks
her back to her apartment . They say goodnight and Ted begins to walk away . The Mother then stops him and asks him to finish the story he was telling her .
When the story is over , they say goodnight again . The Mother takes a step towards Ted and they kiss for the first time , before deciding to carry on their
date .
</item 4>

<item 5>
The Mother (How I Met Your Mother)
In `` The Locket '' , Tracy meets Lily on a train journey . In `` Bass Player Wanted '' , the Mother picks up a hitchhiking Marshall , carrying his son Marvin ,
on her way to Farhampton Inn . On their way , it is revealed that the Mother is a bass player in the band , that is scheduled to play at the wedding reception .
But the band 's leader , Darren , forced her to quit . The Mother ultimately decides to confront Darren and retake the band . She ends up alone at the bar , and
while practicing a speech to give Darren , Darren walks up to her furious the groom 's best man punched him for `` no reason . '' Amused by this , the Mother
laughs , and Darren quits the band in anger . In `` How Your Mother Met Me '' , it is shown that after this incident , the Mother returns to Louis ' summer
cottage not far from the Farhampton Inn where she has been staying for the duration of the wedding weekend . As she walks in the door , Louis proposes to her ,
but she goes outside to think about it for a few minutes .
</item 5>

<item 6>
The Mother (How I Met Your Mother)
April 2 , 2014 . Retrieved April 3 , 2014 . Jump up ^
http://abcnews.go.com/Entertainment/cristin-milioti-sobbed-found-characters-fate-met-mother/story?id=25947923 Jump up ^ Kuchman , Bill ( March 31 , 2014 ) . ``
' HIMYM ' Finale Instant Reaction '' . Retrieved July 7 , 2014 . Jump up ^ Guerrero , Danger ( April 4 , 2014 ) . `` Now There 's A Petition To ' Rewrite And
Reshoot ' The ' How I Met Your Mother ' Ending '' . Retrieved July 7 , 2014 . Jump up ^ Maresca , Rachel ( April 3 , 2014 ) . `` ' How I Met Your Mother '
series finale sparks online petition from fans who want ending changed '' . New York Daily News . Retrieved July 7 , 2014 . Jump up ^ Update for those who 've
been asking : Alt # himym ending will be on s9 DVD and also in the series box set .
</item 6>

<item 7>
The Mother (How I Met Your Mother)
While this incident made Cindy realise that she is a lesbian , it also made the Mother decide to go back into dating , as the kiss was her first in a long time
. Some time after this , a man named Darren approaches The Mother and is welcomed into her band named Superfreakonomics . Darren gradually takes over the band .
In the season 6 opener `` Big Days '' it is revealed Ted meets his future wife `` the day of '' the wedding at which he is the best man . In the episode ``
False Positive '' Robin asks Ted to be her future best man , should she ever get married . In the episode `` Challenge Accepted '' , it is revealed that Ted
meets the mother of his children the day of Barney 's wedding . In the last episode of season 7 , `` The Magician 's Code '' it is shown that Barney will marry
Robin , and Ted will meet the mother `` the day of '' their wedding . On the premiere of season 8 , Ted 's wife appears after Barney and Robin 's wedding ,
outside at the `` Farhampton '' station while holding a yellow umbrella and her bass guitar .
</item 7>

<item 8>
The Mother (How I Met Your Mother)
Death ( edit ) See also : Last Forever In the series finale , it is revealed that six years prior to Ted telling the story to his children , Tracy died in 2024
from an undisclosed illness . In the finale the characters do not directly state that the mother is dead . Ted says that she `` became sick '' and his children
saying that she has been `` gone '' for six years . Many fans expressed considerable disappointment to The Mother 's death . Milioti cried when she learned her
character was supposed to die , but came to accept the ending was what the writers had planned from the beginning . Bill Kuchman from Popculturology said that
The Mother was `` an amazing character '' and that `` over the course of this final season HIMYM made us care about Tracy . Kuchman said that `` asking fans to
drop all of that with a simple line about The Mother getting sick and passing away was a very difficult request '' , that the finale `` advanced too quickly ''
and that `` HIMYM was a victim of its own success on this issue '' . A petition was started , aiming to rewrite and reshoot the finale .
</item 8>

<item 9>
The Mother (How I Met Your Mother)
Rolling Stone . Jump up ^ MacGregor , Rachel ( September 23 , 2014 ) . `` 8 reasons why How I Met Your Mother should 've used its alternative ending '' . Metro
UK . Jump up ^ Stransky , Tanner ( 2013 - 05 - 13 ) . `` ' How I Met Your Mother ' : Burning questions about the mother '' . Entertainment Weekly . ^ Jump up to
: Fallon , Kevin ( 2013 - 05 - 14 ) . `` ' How I Met Your Mother ' Mother Revealed : Meet Cristin Milioti '' . The Daily Beast . Jump up ^ Fallon , Kevin ( 2015
- 11 - 03 ) . `` How Cristin Milioti Met ' Fargo ' -- And Left ' How I Met Your Mother ' Behind '' . The Daily Beast . ^ Jump up to : `` How Your Mother Met Me
'' . How I Met Your Mother . Season 9 . Episode 16 . January 27 , 2014 . Jump up ^ `` Pilot '' . How I Met Your Mother .
</item 9>

<item 10>
The Mother (How I Met Your Mother)
The Mother ( How I Met Your Mother ) - wikipedia The Mother ( How I Met Your Mother ) Jump to : navigation , search Tracy McConnell How I Met Your Mother
character The Mother appearing in `` The Locket '' First appearance `` Lucky Penny ( unseen ) '' `` Something New '' ( seen ) Last appearance `` Last Forever ''
Created by Carter Bays Craig Thomas Portrayed by Cristin Milioti Information Aliases The Mother Gender Female Spouse ( s ) Ted Mosby Significant other ( s ) Max
( deceased former boyfriend ) Louis ( ex-boyfriend ) Children Penny Mosby ( daughter , born in 2015 , played by Lyndsy Fonseca ) Luke Mosby ( son , born in 2017
, played by David Henrie ) Nationality American Tracy McConnell , better known as `` The Mother '' , is the title character from the CBS television sitcom How I
Met Your Mother . The show , narrated by Future Ted , tells the story of how Ted Mosby met The Mother .
</item 10>

<item 11>
The Mother (How I Met Your Mother)
Rolling Stone . Retrieved November 16 , 2014 . ( hide ) How I Met Your Mother Episodes Season 1 Season 2 Season 3 Season 4 Season 5 Season 6 Season 7 Season 8
Season 9 Characters Ted Mosby Marshall Eriksen Lily Aldrin Barney Stinson Robin Scherbatsky The Mother ( Tracy McConnell ) Soundtracks How I Met Your Music
Related articles Awards and nominations The Bro Code Cheerleader effect `` Nothing Suits Me Like a Suit '' Retrieved from ``
https://en.wikipedia.org/w/index.php?title=The_Mother_(How_I_Met_Your_Mother)&oldid=802354471 '' Categories : How I Met Your Mother characters Fictional
characters introduced in 2013 Fictional female musicians Hidden categories : Pages using deprecated image syntax Pages using infobox character with unknown
parameters Talk Contents About Wikipedia Español Italiano Magyar Tiếng Việt Edit links This page was last edited on 25 September 2017 , at 17 : 03 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 11>

<item 12>
The Mother (How I Met Your Mother)
Tracy McConnell appears in 8 episodes from `` Lucky Penny '' to `` The Time Travelers '' as an unseen character ; she was first seen fully in `` Something New
'' and was promoted to a main character in season 9 . The Mother is played by Cristin Milioti . The story of how Ted met The Mother is the framing device behind
the series ; many facts about her are revealed throughout the series , including the fact that Ted once unwittingly owned her umbrella before accidentally
leaving it behind in her apartment . Ted and The Mother meet at the Farhampton train station following Barney Stinson and Robin Scherbatsky 's wedding ; this
scene is shown in `` Last Forever '' , the series finale . The Mother 's death from an unspecified terminal illness in 2024 , also revealed in the series finale
, received a mixed reaction from fans . An alternate ending was released in the ninth season DVD . In the alternate ending , Tracy Mosby is still living when
Ted is telling the story in 2030 .
</item 12>

<item 13>
The Mother (How I Met Your Mother)
Throughout the episode , Ted notes that Cindy had spent most of their first date talking jealously about her roommate . When in Cindy and the mother 's
apartment he picks up many of The Mother 's belongings , attempting to show how compatible he and Cindy are ( thinking the items are Cindy 's ) and glimpses the
mother 's foot as she disappears into her room after taking a shower . Ted finds out at this time that she plays bass guitar in a band . Ted forgets to take the
yellow umbrella with him when he goes out and Future Ted mentions , `` this is how your mother got her yellow umbrella back . '' In `` How Your Mother Met Me ''
, it is revealed that , after Ted left the apartment , the Mother had discovered the umbrella and , upon going to question Cindy , finds her in a state . As she
tried to console her , Cindy said that she was a much better match for Ted , and began to lovingly list all of the reasons that Ted would find the mother
attractive , before spontaneously kissing her , revealing that her jealousy towards her roommate was actually a crush .
</item 13>

<item 14>
The Mother (How I Met Your Mother)
After they start talking , Mitch encourages her to pursue her dreams . The Mother expresses her desire to end poverty by taking up economics in college . On his
first day of teaching as Professor Mosby , as seen in the season 4 finale `` The Leap '' , he is seen in front of the classroom of students , one of which
Future Ted says is the titular mother . But in the first episode of season 5 , `` Definitions '' , it is revealed that he was actually in the wrong classroom --
Economics instead of Architecture . At the same time in `` How Your Mother Met Me '' , the Mother sits her first session in Economics 305 and meets another
graduate student named Cindy ( Rachel Bilson ) , whom she offers to move in with her as her roommate . They see Ted enter the room , but when he announces the
subject , The Mother thinks she is in the wrong room and runs off . She heads back to the room after seeing Ted scramble to his actual classroom . Later , in ``
Girls Versus Suits '' , Ted dates Cindy , not knowing that her roommate is his future wife .
</item 14>

<item 15>
The Mother (How I Met Your Mother)
In a flashforward in `` The Lighthouse '' , Ted proposes to the Mother at the top of the lighthouse near Farhampton Inn . She immediately accepts . In another
flashfoward in `` Unpause '' , the Mother is revealed to be pregnant with their second child , Luke , in the year 2017 . She goes into labor while she and Ted
are staying at Farhampton . Name ( edit ) The Mother 's real name is not revealed until the series finale , `` Last Forever '' . When Ted meets her at the
Farhampton train station , she reveals that her name is Tracy McConnell . In the season 1 episode `` Belly Full of Turkey '' , Ted meets a stripper named Tracy
and says `` ... that , kids , is the true story of how I met your mother '' . The children react in surprise and appear to believe Ted before he admits he is
joking , which led some fans to correctly guess that The Mother 's name is Tracy .
</item 15>

<item 16>
The Mother (How I Met Your Mother)
In the video , future Ted is heard saying , `` ... When I think how lucky I am to wake up next to your mom every morning , I ca n't help but be amazed how easy
it all really was ... '' , indirectly stating that The Mother is alive . The video ends right after the train passes at Farhampton station and credits start
rolling , implying that Ted never went back to Robin as he lived a successful married life with Tracy Mosby . Contents ( hide ) 1 Casting 2 Character history
2.1 Name 3 Death 4 Notes 5 References Casting ( edit ) During its first eight seasons , the successful sitcom How I Met Your Mother often hinted at the unseen
character of The Mother . Well - known actresses often made guest appearances on the show . Many fans expected that another would play one of the most - wanted
roles in Hollywood , but creators Carter Bays and Craig Thomas wanted an unknown .
</item 16>

<item 17>
The Mother (How I Met Your Mother)
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
The Mother (How I Met Your Mother)
Jump up ^ `` Pilot '' . How I Met Your Mother . Season 1 . Episode 1 . September 19 , 2005 . CBS . ^ Jump up to : Kuchman , Bill ( April 4 , 2014 ) . `` ' How I
Met Your Mother ' ' Last Forever ' Recap : A Divisive Finale and What It Means for ' HIMYM ' '' . Retrieved July 7 , 2014 . Jump up ^ Rullo , Samantha ( 10
March 2014 ) . `` What is The Mother 's Name on ' How I Met Your Mother ' ? Episode Title Might Hold the Secret '' . Retrieved July 7 , 2014 . Jump up ^ ``
HIMYM Tomatometer Watch : Series Finale Currently Rotten - Majority of critics disappointed by ' Last Forever ' '' . Rotten Tomatoes. April 2 , 2014 . Retrieved
April 3 , 2014 .
</item 18>

<item 19>
The Mother (How I Met Your Mother)
In the season 8 episode `` Band or DJ ? , '' Ted runs into Cindy on the subway and tells her that the band Barney and Robin hired to play at their wedding
cancelled at the last minute . The end result of the encounter is that Cindy 's ( now ex - ) roommate 's band plays at Barney and Robin 's wedding . The Mother
is first shown meeting Louis in `` How Your Mother Met Me '' as she is left to carry the band equipment while the now - lead band member Darren talks to his
fans . Later at MacLaren 's Pub , she tells him she 's not yet ready to date . Louis asks her to give him a call if she changes her mind and they begin dating
not long after . The Mother meets all of Ted 's best friends ( Barney , Lily , Marshall and Robin ) before she meets him . The Mother is responsible for
convincing Barney to pursue Robin , as revealed through a flashback in `` Platonish '' . In `` The Locket '' , Tracy meets Lily on a train journey .
</item 19>

<item 20>
The Mother (How I Met Your Mother)
Using Anne Hathaway and Amy Adams as examples , Thomas said that `` We did n't want it to be a big famous star because we did n't want the wider audience to
have associations with whatever actress this would be ... The whole idea is that Ted 's never seen this woman before , so it better feel that way to the
audience '' , similar to how Cobie Smulders being cast as Robin Scherbatsky had `` kept the show alive '' when it began . Bays and Thomas also did not want a
large casting call . They chose Cristin Milioti after seeing her on 30 Rock and Once ; her musical ability was also helpful , as The Mother had been described
as a band member . After competing for the role against at least two others , Milioti filmed her first scene -- for the last episode of season 8 -- having never
watched How I Met Your Mother ; she recalled , `` I had ignorance on my side . So I did n't know what it meant . '' Milioti learned of the character 's
importance only after binge watching the show during the summer .
</item 20>
=== END ITEM id=86abfd9f39e89612 ===

=== ITEM id=253c0c9a7f06aa70 ===
Gold sentences and facts:
Sentence 0: On the November 19 , 1999 , episode of Millionaire , Carpenter proceeded to advance to the million - dollar question without using any lifelines . He then used his Phone - A-Friend to call his father not for help , but rather to tell him he was going to win the game . Carpenter answered the question correctly and became the show 's first millionaire . His win gave him national recognition and led to multiple talk show appearances , as well as reappearances on Millionaire itself .
  Fact 0.0: On the November 19, 1999 episode of Millionaire, Carpenter advanced to the million-dollar question.
  Fact 0.1: Carpenter advanced to the million-dollar question without using any lifelines.
  Fact 0.2: Carpenter used Phone-A-Friend to call his father.
  Fact 0.3: Carpenter did not call his father for help with the question.
  Fact 0.4: Carpenter called his father to tell him he was going to win the game.
  Fact 0.5: Carpenter answered the million-dollar question correctly.
  Fact 0.6: Carpenter became the show's first millionaire.
  Fact 0.7: Carpenter's win gave him national recognition.
  Fact 0.8: Carpenter's win led to multiple talk show appearances.
  Fact 0.9: Carpenter's win led to reappearances on Millionaire itself.

Retrieved items:
<item 1>
John Carpenter (game show contestant)
He later participated as part of the Mob on NBC 's 1 vs. 100 on October 27 , 2006 , and as a contestant on the Game Show Network game show Grand Slam .
Carpenter appeared on the August 16 , 2009 episode of Millionaire in prime time for its tenth anniversary . In the audience with him were his father , his wife
, and his son . Additionally , he was also the first expert in the `` Ask the Expert '' lifeline for the eighth season of the syndicated series . See also (
edit ) Biography portal List of Who Wants to Be a Millionaire ? top prize winners References ( edit ) Jump up ^ `` Millionaire Makeovers ! '' . People . Vol. 54
no . 20 . Time Inc . November 13 , 2000 . Archived from the original on September 11 , 2015 . Retrieved July 8 , 2015 . Jump up ^ Petrozello , Donna ( February
3 , 2000 ) . `` Million - plu $ reply an educated guess '' . New York Daily News . p. 101 .
</item 1>

<item 2>
John Carpenter (game show contestant)
, 15 Years After It Premiered '' . Huffington Post . Archived from the original on August 22 , 2015 . Retrieved July 9 , 2015 . Jump up ^ de Moraes , Lisa (
November 23 , 1999 ) . `` Drab ' Millionaire ' Winner Emerges as a Media Animal '' . The Washington Post . p . C07 . Jump up ^ Moore , Frazier ( January 6 ,
2001 ) . `` Wizard of ' Oz ' lives with permanent reminder of gritty show '' . The San Diego Union Tribune . p . E6 . Jump up ^ `` Matching Wits with the
Million - Dollar Mind : The World ; s Hardest Trivia Quizzes from America 's First Quiz Show Millionaire '' . The Book Depository . Archived from the original
on October 25 , 2015 . Retrieved October 24 , 2015 . Jump up ^ Deggans , Eric ( May 12 , 2000 ) . `` Miami ' Millionaire ' gets 2nd shot at final answer '' .
St.
</item 2>

<item 3>
John Carpenter (game show contestant)
Carpenter answered the question correctly and became the show 's first millionaire . His win gave him national recognition and led to multiple talk show
appearances , as well as reappearances on Millionaire itself . Contents ( hide ) 1 Career and family 2 Who Wants to Be a Millionaire 3 Later work 3.1 Other game
show appearances 4 See also 5 References 6 External links Career and family ( edit ) Carpenter is from Northampton , Massachusetts . His father , Tom , worked
as a computer program analyst for the Department of Veterans Affairs , while his mother , Gail , served as an administrative assistant for the Massachusetts
Audubon Society . In 1986 , he enrolled at Rutgers University and graduated in 1990 with a degree in economics . In January 1991 , he joined the Internal
Revenue Service after completing government exams and tests . In November 1996 , Carpenter met his future wife , Deborah , who was studying for a master 's
degree at Southern Connecticut State University and worked as a manager of a Fleet Bank branch in New Haven . They married in August 1998 .
</item 3>

<item 4>
John Carpenter (game show contestant)
The $1 million question was , `` Which of these U.S. Presidents appeared on the television series ' Laugh - In ' ? '' , with the choices being A ) Lyndon
Johnson , B) Richard Nixon , C ) Jimmy Carter , and D ) Gerald Ford . Carpenter used his Phone - A-Friend lifeline to call his father not for help , but rather
to inform him that he knew the answer . Carpenter later explained , `` I thought I 'd look so cocky if I did n't use any lifelines , so I faked it . '' With his
win , Carpenter became the first contestant in the worldwide Millionaire franchise to win the show 's top prize . He said that the only question that had
flustered him was one which asked for the location of the Gunfight at the O.K. Corral . Carpenter eventually remembered that the film Tombstone included the
gunfight , and he replied correctly with the answer ' Tombstone , Arizona ' . While taking a vacation after his win , Carpenter considered quitting his job with
the IRS , but eventually decided against it .
</item 4>

<item 5>
John Carpenter (game show contestant)
He explained to Kiplinger 's Personal Finance that `` after the taxes , it 's not change - your - life kind of money if you want to eat every day . '' Carpenter
also described the fame as having a bigger impact on his life than the money , later stating : `` The money does n't change your life . What happens afterwards
might . '' Later work ( edit ) Shortly after winning on Millionaire , Carpenter played himself in a Saturday Night Live skit . Donald Trump , played by Darrell
Hammond , announced that Carpenter would be his running - mate in the presidential election . Afterward , Carpenter pretended to call his father , then shouted
, `` Live from New York , it 's Saturday Night ! '' Carpenter also appeared on Good Morning America , Oprah Winfrey Show , Live with Regis and Kathie Lee , and
Late Show with David Letterman . Carpenter appeared as himself in the second half of the fourth season of Oz . He plays a contestant in a fictional TV game show
called Up Your Ante that the prisoners in Em City are watching .
</item 5>

<item 6>
John Carpenter (game show contestant)
`` Miami ' Millionaire ' gets 2nd shot at final answer '' . St. Petersburg Times . Archived from the original on April 5 , 2008 . Retrieved October 9 , 2014 .
Jump up ^ Bracht , Mel ( May 26 , 2000 ) . `` Money is n't the root of happiness : Tulsan has more fun in 2nd Millionaire gig '' . NewsOK . Oklahoma Publishing
Company . Archived from the original on March 13 , 2017 . Retrieved October 9 , 2014 . Jump up ^ Super Millionaire . Season 1 . Episode 2 . February 23 , 2004 .
ABC . Jump up ^ 1 vs. 100 . Season 1 . Episode 3 . October 27 , 2006 . NBC . Jump up ^ Owen , Rob ( August 2 , 2007 ) . `` Dennis Miller rallies around game
show all - stars '' . Pittsburgh Post-Gazette . p . WE - 33 .
</item 6>

<item 7>
John Carpenter (game show contestant)
They married in August 1998 . At the time of his appearance on Millionaire , he was 31 years old . When he revealed his profession as an IRS officer on
Millionaire , Carpenter was playfully booed by the audience . Who Wants to Be a Millionaire ( edit ) $1 million ( 15 of 15 ) - no time limit Which of these U.S.
Presidents appeared on the television series `` Laugh - In '' ? A : Lyndon Johnson B : Richard Nixon C : Jimmy Carter D: Gerald Ford Carpenter was originally
uninterested in Millionaire but eventually tuned in one night after dinner while having friends over at his house . When he found the show 's higher - tier
questions to not be , in his words , `` any more difficult '' than the lower - tier ones , he decided to call in to the show 's hotline for a chance to become a
contestant . Carpenter answered all of the hotline questions correctly and was on the show within two days . Host Regis Philbin described Carpenter as having ``
cruised right through those first fourteen questions , '' he had proceeded to reach the final question without using any of his lifelines .
</item 7>

<item 8>
John Carpenter (game show contestant)
The show within the show is hosted by Gordon Elliott , with Eartha Kitt and Didi Conn appearing as celebrity participants . With Rod L. Evans , Carpenter
co-authored a trivia book titled Matching Wits With the Million - Dollar Mind : The World 's Hardest Trivia Quizzes From America 's First Quiz Show Millionaire
. The book was published by Berkley Books in 2002 . Other game show appearances ( edit ) In 2000 , Carpenter appeared in the Who Wants to Be a Millionaire
Champions Edition , in which previous contestants who won $250,000 -- $1,000,000 played again , with half of their additional winnings from the Champions
Edition going to a charity of their choice . Carpenter won $250,000 , bringing his total Millionaire winnings to $1,250,000 . In 2004 , Carpenter participated
in Super Millionaire , as one of the `` Three Wise Men '' on the episode during which Robert `` Bob - O '' Essig won $1,000,000 . He later participated as part
of the Mob on NBC 's 1 vs.
</item 8>

<item 9>
John Carpenter (game show contestant)
Retrieved September 6 , 2009 . ^ Jump up to : `` Who Wants to Be a Millionaire '' . Gameshow Hall of Fame . GSN . January 21 , 2007 . ^ Jump up to : Vigoda ,
Arlene ( November 22 , 1999 ) . `` Million - dollar winner untaxed by celebrity '' . USA Today . Gannett Company . p. 1D . Jump up ^ `` Taxman scoops a million
'' . BBC News . November 21 , 1999 . Archived from the original on June 21 , 2015 . Retrieved August 1 , 2014 . Jump up ^ Davis , Kristin ( November 2000 ) . ``
I 'm Rich ! ( Now what ? ) '' . Kiplinger 's Personal Finance . pp. 93 -- 94 . ^ Jump up to : Duca , Lauren ( August 15 , 2014 ) . `` The Final Answer On Who
Wants To Be A Millionaire ? , 15 Years After It Premiered '' .
</item 9>

<item 10>
John Carpenter (game show contestant)
John Carpenter ( game show contestant ) - wikipedia John Carpenter ( game show contestant ) Jump to : navigation , search John Carpenter 1968 ( age 48 -- 49 )
Education Rutgers University Occupation IRS agent Known for First top prize winner on Who Wants to Be a Millionaire Home town Northampton , Massachusetts John
Carpenter ( born c. 1968 ) is an American game show contestant and IRS agent . He is best known for becoming the first top prize winner on the United States
version of Who Wants to Be a Millionaire . He held the record for the largest single win in United States game show history , until it was broken by Rahim
Oberholtzer who won $1.12 million on another U.S. quiz show , Twenty One . Carpenter was also the first top prize winner among all international versions of the
Who Wants to Be a Millionaire ? series . On the November 19 , 1999 , episode of Millionaire , Carpenter proceeded to advance to the million - dollar question
without using any lifelines . He then used his Phone - A-Friend to call his father not for help , but rather to tell him he was going to win the game .
</item 10>
=== END ITEM id=253c0c9a7f06aa70 ===

=== ITEM id=e0323f7974a84155 ===
Gold sentences and facts:
Sentence 0: `` Rip It Up '' was a 1983 single by Scottish post-punk band Orange Juice . It was the second single to be released from their 1982 album of the same name . The song became the band 's only UK top 40 success , reaching no . 8 in the chart . `` Rip It Up '' signalled a departure from the sound of the band 's earlier singles , with Chic - influenced guitars and using a synthesiser to create a more disco - oriented sound .
  Fact 0.0: 'Rip It Up' was a 1983 single by Scottish post-punk band Orange Juice.
  Fact 0.1: 'Rip It Up' was the second single released from Orange Juice's 1982 album of the same name.
  Fact 0.2: 'Rip It Up' became Orange Juice's only UK top 40 success.
  Fact 0.3: 'Rip It Up' reached no. 8 in the chart.
  Fact 0.4: 'Rip It Up' signalled a departure from the sound of the band's earlier singles.
  Fact 0.5: 'Rip It Up' had Chic-influenced guitars.
  Fact 0.6: 'Rip It Up' used a synthesiser to create a more disco-oriented sound.
Sentence 1: `` Rip It Up '' Single by Orange Juice from the album Rip It Up B - side `` Snake Charmer '' `` A Sad Lament '' Released February 1983 Format 7 '' 12 '' Recorded Berwick Street Studios , London Genre Post-punk Label Polydor Songwriter ( s ) Edwyn Collins Producer ( s ) Martin Hayles Orange Juice singles chronology `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' ( 1983 ) `` Flesh of My Flesh '' ( 1983 ) `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' ( 1983 ) `` Flesh of My Flesh '' ( 1983 )
  Fact 1.0: 'Rip It Up' is a single by Orange Juice from the album Rip It Up.
  Fact 1.1: The B-side of 'Rip It Up' is 'Snake Charmer'.
  Fact 1.2: The B-side of 'Rip It Up' is 'A Sad Lament'.
  Fact 1.3: 'Rip It Up' was released in February 1983.
  Fact 1.4: 'Rip It Up' was released in 7-inch and 12-inch formats.
  Fact 1.5: 'Rip It Up' was recorded at Berwick Street Studios, London.
  Fact 1.6: 'Rip It Up' is in the post-punk genre.
  Fact 1.7: 'Rip It Up' was released on the Polydor label.
  Fact 1.8: 'Rip It Up' was songwritten by Edwyn Collins.
  Fact 1.9: 'Rip It Up' was produced by Martin Hayles.
  Fact 1.10: Orange Juice's singles chronology lists 'I Ca n't Help Myself' (1982), 'Rip It Up' (1983) and 'Flesh of My Flesh' (1983).

Retrieved items:
<item 1>
Rip It Up (Orange Juice song)
Rip It Up ( Orange Juice song ) - wikipedia Rip It Up ( Orange Juice song ) Jump to : navigation , search `` Rip It Up '' Single by Orange Juice from the album
Rip It Up B - side `` Snake Charmer '' `` A Sad Lament '' Released February 1983 Format 7 '' 12 '' Recorded Berwick Street Studios , London Genre Post-punk
Label Polydor Songwriter ( s ) Edwyn Collins Producer ( s ) Martin Hayles Orange Juice singles chronology `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' (
1983 ) `` Flesh of My Flesh '' ( 1983 ) `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' ( 1983 ) `` Flesh of My Flesh '' ( 1983 ) `` Rip It Up '' was a 1983
single by Scottish post-punk band Orange Juice . It was the second single to be released from their 1982 album of the same name . The song became the band 's
only UK top 40 success , reaching no . 8 in the chart .
</item 1>

<item 2>
Total Eclipse of the Heart
Video performances have also been released on Tyler 's DVDs , Bonnie on Tour ( 2006 ) and the DVD edition of Live in Germany 1993 . Credits and personnel ( edit
) Credits adapted from AllMusic ( from the album , Faster Than the Speed of Night ) : Bonnie Tyler -- lead vocals Rick Derringer -- guitar Steve Buslowe -- bass
guitar Roy Bittan -- piano Larry Fast -- synthesizers Steve Margoshes -- additional synths Max Weinberg -- drums Jimmy Maelen -- percussion Holly Sherwood --
lead backing vocals Rory Dodd -- `` Turn around '' and backing vocals Eric Troyer -- backing vocals Other versions by Bonnie Tyler ( edit ) Since the original
release in 1983 , Tyler has re-recorded the song several times for albums and subsequent single releases . Her first and most successful re-recording of the
song was released in 2003 . Tyler recorded a French / English duet version called `` Si demain ... ( Turn Around ) '' with Kareen Antonn . It peaked at number
one in France and Belgium . Tyler released another version of the song in 2004 as a duet with Peter Brocklehurst on his album For You .
</item 2>

<item 3>
Rip It Up (Orange Juice song)
Track listing ( edit ) Single 7 '' No . Title Writer ( s ) Length 1 . `` Rip It Up '' Edwyn Collins 3 : 51 2 . `` Snake Charmer '' Malcolm Ross 4 : 43 Double 7
'' No . Title Writer ( s ) Length 1 . `` Rip It Up '' Edwyn Collins 2 . `` Snake Charmer '' Malcolm Ross 3 . `` Love Sick '' ( Live ) Edwyn Collins 4 . `` A Sad
Lament '' Edwyn Collins 12 '' No . Title Writer ( s ) Length 1 . `` Rip It Up '' ( Long Version ) Edwyn Collins 2 .
</item 3>

<item 4>
After leaving RCA in 1981, Bonnie Tyler recruited manager David Aspden and asked Jim Steinman to produce her. Steinman and Rory Dodd performed “Total Eclipse of
the Heart” for her in 1982, and Steinman selected the recording band. The song’s popularity surged during the 2015 and 2017 solar eclipses, with major increases
in streams and sales. Covers included Westlife’s promotional version and Yuridia’s Spanish-language “Eclipse Total del Amor
</item 4>

<item 5>
Total Eclipse of the Heart
.. ( Turn Around ) '' `` Si tout s'arrête ( It 's a Heartache ) `` Darlin ' '' Wings `` Louise '' Rocks and Honey `` This Is Gonna Hurt '' `` Believe in Me ''
`` What You Need from Me '' `` Love Is the Knife '' `` Mom '' Collaborations `` A Rockin ' Good Way ( to Mess Around and Fall in Love ) '' `` Islands '' ``
Vergiß Es ( Forget It ) '' `` Amour Éternel ( Eternal Flame ) '' `` Love 's Holding On '' Other songs `` Sayonara Tokyo '' `` Here She Comes '' `` The Desert Is
in Your Heart '' `` I Do n't Know How to Love Him '' Westlife Nicky Byrne Kian Egan Mark Feehily Shane Filan Brian McFadden Albums Studio albums Westlife Coast
to Coast World of Our Own Turnaround Allow Us to Be Frank Face to Face The Love Album Back Home Where We Are Gravity Compilations Unbreakable : The Greatest
Hits Volume 1 Greatest Hits Videos Video albums The Karaoke Collection Concert DVD Where We Are Tour : Live from the O2 Concert tours Where Dreams Come True
Tour World of Our Own Tour Unbreakable Tour Turnaround Tour No.
</item 5>

<item 6>
The Rolling Stones
Following the success of Some Girls , the band released their next album Emotional Rescue ( UK 1 ; US 1 ) in mid-1980 . During the recording sessions of the
album , a rift between Jagger and Richards was slowly beginning to form . Richards wanted to tour in summer or autumn of 1980 to promote the new album . Much to
his disappointment , Jagger declined . Emotional Rescue hit the top of the charts on both sides of the Atlantic and the title track reached No. 3 in the US .
The Rolling Stones performing in December 1981 In early 1981 , the group reconvened and decided to tour the US that year , leaving little time to write and
record a new album , as well as rehearse for the tour . That year 's resulting album , Tattoo You ( UK 2 ; US 1 ) , featured a number of outtakes , including
lead single `` Start Me Up '' , which reached No. 2 in the US and ranked No. 22 on Billboard 's Hot 100 year - end chart . Two songs ( `` Waiting on a Friend ''
( US No.
</item 6>

<item 7>
A fragment of the Rolling Stones’ singles discography lists releases from “You Got Me Rocking,” “Out of Tears” and “Anybody Seen My Baby?” through “Doom and
Gloom” and “One More Shot,” including live, remix and paired tracks. It also notes regional releases in Japan, France and Germany, then begins a UK and US album
discography section covering 1964–1967.
</item 7>

<item 8>
Rip It Up (Orange Juice song)
`` Rip It Up '' ( Long Version ) Edwyn Collins 2 . `` A Sad Lament '' ( Long Version ) Edwyn Collins Chart positions ( edit ) Chart ( 1983 ) Peak position UK
Singles Chart 8 New Zealand Singles Chart 42 References ( edit ) Jump up ^ http://www.rocklistmusic.co.uk/nme_500_greatest_songs_2014.htm Jump up ^
http://pitchfork.com/features/lists-and-guides/9700-the-200-best-songs-of-the-1980s/?page=3 ^ Jump up to : `` Buzzcocks : Boredom / Orange Juice : Rip It Up ''
. Stylus Magazine . 25 August 2004 . Retrieved 26 May 2013 . ^ Jump up to : `` Orange Juice - Rip It Up 12 '' . Discogs . Retrieved 26 May 2013 . Jump up ^ ``
Orange Juice - Rip It Up '' . Discogs . Retrieved 26 May 2013 . Jump up ^ `` Orange Juice - Rip It Up '' . Discogs . Retrieved 26 May 2013 .
</item 8>

<item 9>
Rip It Up (Orange Juice song)
Official Charts Company . Retrieved 26 May 2013 . External links ( edit ) Music video on YouTube ( hide ) Orange Juice Edwyn Collins James Kirk David McClymont
Steven Daly Malcolm Ross Zeke Manyika Studio albums You Ca n't Hide Your Love Forever Rip It Up Texas Fever The Orange Juice Singles `` Falling and Laughing ''
`` Rip It Up '' Compilations Ostrich Churchyard The Heather 's on Fire The Glasgow School Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Rip_It_Up_(Orange_Juice_song)&oldid=751734896 '' Categories : 1983 singles Orange Juice ( band ) songs 1983 songs
Polydor Records singles Songs written by Edwyn Collins Hidden categories : Use dmy dates from May 2015 Use British English from May 2015 All articles with
unsourced statements Articles with unsourced statements from August 2013 Track listings with deprecated parameters Talk Contents About Wikipedia Add links This
page was last edited on 27 November 2016 , at 15 : 08 . About Wikipedia
</item 9>

<item 10>
Rip It Up (Orange Juice song)
8 in the chart . `` Rip It Up '' signalled a departure from the sound of the band 's earlier singles , with Chic - influenced guitars and using a synthesiser to
create a more disco - oriented sound . The song was sampled in 2009 by British soul singer Beverley Knight on her song `` In Your Shoes '' from the album 100 %
. In 2014 , NME ranked it at number 216 in its list of The 500 Greatest Songs of All Time . It was also included by Pitchfork at number 157 in a list of The
Best 200 Songs of the 1980s . Contents ( hide ) 1 Recording and influences 2 Music video 3 UK single release 3.1 Track listing 4 Chart positions 5 References 6
External links Recording and influences ( edit ) Roland TB - 303 The song was recorded as part of the sessions for Orange Juice 's second studio album and would
go on to become the title track of said album .
</item 10>

<item 11>
After *Some Girls*, the Rolling Stones released *Emotional Rescue* in 1980; it topped the UK and US charts, while its title track reached No. 3 in the US. A
rift grew between Mick Jagger, who declined to tour, and Keith Richards, who wanted a 1980 tour. The band reunited in 1981, chose to tour the US, and released
*Tattoo You*, largely built from outtakes. Its lead single, “Start Me
</item 11>

<item 12>
Can't Get You Out of My Head
Jump up ^ Morley , Paul ( 13 March 2011 ) . `` Paul Morley on music '' . The Observer . Retrieved 13 December 2013 . Jump up ^ `` Words and Music : A History of
Pop in the Shape of a City ( Paperback ) '' . Amazon.com ( UK ) . Retrieved 13 December 2013 . Jump up ^ Railton , Diane ; Watson , Paul ( 2005 ) . `` Naughty
Girls and Red Blooded Women ( Representations of Female Heterosexuality in Music Video ) '' . Feminist Media Studies . 5 ( 1 ) . doi : 10.1080 /
14680770500058207 . Jump up ^ `` One Big Sunday 2001 -- Leicester - Kylie Minogue '' . BBC . 2 August 2001 . Retrieved 21 August 2013 . Jump up ^ `` In pictures
: MTV Europe Awards 2001 '' . BBC . 8 November 2001 . Retrieved 21 August 2013 .
</item 12>

<item 13>
The Rolling Stones
Numbers from various concerts and rehearsals ( mostly acoustic ) made up Stripped ( UK 9 ; US 9 ) , which featured a cover of Bob Dylan 's `` Like a Rolling
Stone '' , as well as infrequently played songs like `` Shine a Light '' , `` Sweet Virginia '' and `` The Spider and the Fly '' . On 8 September 1994 , the
Stones performed their new song `` Love Is Strong '' as well as `` Start Me Up '' at the 1994 MTV Video Music Awards at Radio City Music Hall in New York . The
band received the Lifetime Achievement Award at the ceremony . The Rolling Stones were the first major recording artists to broadcast a concert over the
Internet ; a 20 - minute video was broadcast on 18 November 1994 using the Mbone at 10 frames per second . The broadcast , engineered by Thinking Pictures and
financed by Sun Microsystems , was one of the first demonstrations of streaming video ; while it was not a true webcast , it introduced many to the technology .
The Rolling Stones ended the 1990s with the album Bridges to Babylon ( UK 6 ; US 3 ) , released in 1997 to mixed reviews .
</item 13>

<item 14>
Rip It Up (Orange Juice song)
It marked a departure from their previous guitar - pop based material , instead utilising Chic style guitar - funk and a bubbling Roland TB - 303 synthesiser
bassline , becoming the first chart single to feature the instrument . The song also features a snatch of the guitar riff from `` Boredom '' , a song by
Buzzcocks that featured on their debut Spiral Scratch EP . The riff chimes briefly in , just as Collins namechecks the song in the lyrics claiming that `` ...
and my favourite song is entitled ' Boredom ' . '' Backing vocals on the song were provided by Paul Quinn , the lead singer of fellow Scottish band Bourgie
Bourgie , with whom Collins would later record a single in 1984 , a cover of the Velvet Underground song `` Pale Blue Eyes . '' Music video ( edit ) The video
opens with the band in a futuristic , but cheaply constructed , control room as they sing , dance and operate various controls . The band then watch themselves
on a monitor screen as they walk down a rainy British high street dressed in incongruous , brightly coloured summer clothes .
</item 14>

<item 15>
Kirsty MacColl’s country-pop single “There’s a Guy Works Down the Chip Shop Swears He’s Elvis,” co-written with Philip Rambow, was released by Polydor in May
1981 from *Desperate Character*. Her first hit, it reached No. 14 in the UK, staying on the chart for nine weeks, and No. 9 in Ireland. A US promotional version
substituted “truck stop” for “chip shop.” Elisabeth Andreasson covered
</item 15>

<item 16>
Orange Juice released “Rip It Up” in February 1983 as the second single from their album of the same name. Written by Edwyn Collins and produced by Martin
Hayles, it marked a shift from the band’s guitar-pop toward Chic-inspired funk and disco, featuring a Roland TB-303 bassline and a Buzzcocks “Boredom” riff. It
became their only UK Top 40 hit, peaking at No. 8. The 7-inch B-side was
</item 16>

<item 17>
Since its release, “Can’t Get You Out of My Head” has featured on every Kylie Minogue concert tour through 2013 except the 2012 Anti Tour. It appeared on the
2001 On a Night Like This tour, where AllMusic’s Tim DiGravina praised its passion and fire, and in the encore of the KylieFever2002 tour. Minogue later
performed a Steve Anderson remix at promotional concerts for *Kiss Me Once*, the 2014 Commonwealth
</item 17>

<item 18>
Rip It Up (Orange Juice song)
The video then cuts back to the control room , this time with the band playing their instruments superimposed over it , before returning to more scenes of a
British city in torrential rain as the band walk around in scuba diving gear . The video finally cuts back to the band playing in a silver foil covered room ,
before superimposing them over a pile of random photographs . UK single release ( edit ) `` Rip It Up '' was released as a single in the UK in February 1983 .
The seven inch vinyl version of the single was available in three versions , a double pack including a second seven - inch and a fold out poster , along with
two versions of the standard release , initially with a silver injection moulded labels , and then subsequently with paper printed labels . The song was also
released on twelve inch vinyl , with extended versions of the title track and B - side . All versions were housed in a paper sleeve depicting a US P - 40
Warhawk fighter plane ( decorated with eyes and teeth ) partially submerged , tail first , in the sea , drawn by Edwyn Collins . Track listing ( edit ) Single 7
'' No .
</item 18>

<item 19>
Total Eclipse of the Heart
54 . French would recall : `` I just thought oh well that was great ... I 've ( worked with ) Mike Stock and Matt Aitken and it was a dream come true ... we
tried and I had a great time ... And then about two months later I had a call out of the blue from Mike saying the buzz will not die down on this track so we
're going to re-record the beginning ... and we 're going to re-release it at the beginning of 1995 . '' According to French , her remake of `` Total Eclipse of
the Heart '' became popular in the UK and the US in distinct remixes : `` the slower version was the one that actually took a hold in the UK where originally
they started with the fast one and then decided to go with the ( remix which began ) in the same vein as the Bonnie Tyler version ( and then ) sped up when the
chorus came in ... In the US it was the ( remix ) which was fast all the way through . '' Weekly charts ( edit ) Chart ( 1994 ) Peak position UK Singles (
Official Charts Company ) 54 Chart ( 1995 ) Peak position Australia ( ARIA ) Belgium ( Ultratop 50
</item 19>

<item 20>
Rip It Up (Orange Juice song)
Discogs . Retrieved 26 May 2013 . ^ Jump up to : `` Orange Juice - Rip It Up ( Song ) '' . charts.org.nz . Retrieved 26 May 2013 . Jump up ^ `` Orange Juice -
Rip It Up '' . Discogs . Retrieved 26 May 2013 . Jump up ^ `` Orange Juice '' . Official Charts Company . Retrieved 26 May 2013 .
</item 20>
=== END ITEM id=e0323f7974a84155 ===

=== ITEM id=b748c21e64c377dc ===
Gold sentences and facts:
Sentence 0: Marc Rosset (born 7 November 1970) is a former professional tennis player from Switzerland who is best remembered for winning the men's singles gold medal at the 1992 Olympic Games.
  Fact 0.0: Marc Rosset was born on 7 November 1970.
  Fact 0.1: Marc Rosset is a former professional tennis player.
  Fact 0.2: Marc Rosset is from Switzerland.
  Fact 0.3: Marc Rosset is best remembered for winning the men's singles gold medal at the 1992 Olympic Games.
Sentence 1: Maksim "Max" Mirnyi (Belarusian: Максім Мікалаевіч Мірны ] ) (Russian: Максим Николаевич Мирный ] ) (born 6 July 1977, in Minsk) is a Belarusian professional tennis player.
  Fact 1.0: Maksim Mirnyi, also known as Max Mirnyi, was born on 6 July 1977 in Minsk.
  Fact 1.1: Maksim Mirnyi's Belarusian name is Максім Мікалаевіч Мірны.
  Fact 1.2: Maksim Mirnyi's Russian name is Максим Николаевич Мирный.
  Fact 1.3: Maksim Mirnyi is a Belarusian professional tennis player.

Retrieved items:
<item 1>
2004 Canada Masters – Doubles
The 2004 Canada Masters – Doubles was the men's singles event of the one hundred and fifteenth edition of the Canada Masters; a WTA Tier I tournament and the
most prestigious men's tennis tournament held in Canada.

 Mahesh Bhupathi and Max Mirnyi were the defending champions.

 They were both present but did not compete together.

 Mirnyi partnered with Jonas Björkman, but Bhupathi and partner Leander Paes defeated them 6–4, 6–2, in the final.
</item 1>

<item 2>
Marc Rosset
Marc Rosset (born 7 November 1970) is a former professional tennis player from Switzerland who is best remembered for winning the men's singles gold medal at
the 1992 Olympic Games.

 He also won one Grand Slam doubles title at the French Open in 1992 partnering compatriot Jakob Hlasek.
</item 2>

<item 3>
Martin Legner
Martin Legner (born December 17, 1961 in Tyrol) is a professional Austrian wheelchair tennis player who has been ranked number one for wheelchair doubles.

 Legner has won the Australian Open doubles title four times with Robin Ammerlaan since 2000, and has won eight doubles titles.

 Six of them are Australian Open Titles, the other two being French Open titles.

 He has won one French Open and one Australian Open singles title.

 He has represented his country at every Summer Paralympics since 1992, and has competed in both singles and doubles at all of those Games.

 His favorite surfaces are clay and hard court.

 As of April 7, 2007 his highest singles rank was number three.

 Also of that date, he was ranked number six for singles and doubles.

 His wheelchair is manufactured by Kronbickler.

 Legner is a fan of Bob Marley, and listens to his music aside from tennis.
</item 3>

<item 4>
The material compiles tennis results and player biographies. Sherwood Stewart and Ferdi Taygan won the 1982 French Open doubles and finished runner-up at the
Volvo Masters and U.S. Pro Indoor; Stewart later partnered others. Jorge Lozano, a Mexican doubles No. 4, won nine doubles titles, including two French Open
mixed doubles crowns, and captained Mexico’s Davis Cup team. Brazilian Carlos Fernandes reached the 1961 French Open quarterfinals. Argentine Javier Fr
</item 4>

<item 5>
Ferdi Taygan was a Turkish-American former pro. Indian star Mahesh Bhupathi won major mixed-doubles milestones, founded the IPTL and a tennis academy in India
and UAE, and captained India’s Davis Cup team; he and Leander Paes won the 2004 Canada Masters doubles. Other profiles include Latvian Ernests Gulbis (six ATP
titles, French Open semifinalist, former No. 10), Austrian wheelchair champion Martin Legner, former world
</item 5>

<item 6>
2012 US Open – Men's Doubles
Jürgen Melzer and Philipp Petzschner were the defending champions, but lost in the second round to Jamie Delgado and Ken Skupski.

 Melzer and Petzschner needed a wildcard to compete because they forgot to sign up.

<br>
</item 6>

<item 7>
2001 Milan Indoor – Singles
Marc Rosset was the defending champion at the Milan Indoor tennis tournament but lost in the second round to Greg Rusedski.
</item 7>

<item 8>
Max Mirnyi
Maksim "Max" Mirnyi (Belarusian: Максім Мікалаевіч Мірны ] ) (Russian: Максим Николаевич Мирный ] ) (born 6 July 1977, in Minsk) is a Belarusian professional
tennis player.
</item 8>

<item 9>
In 2009, Roger Federer won the French Open and Wimbledon, completed the Career Grand Slam, and claimed a record 15th major; he also won Masters titles in Madrid
and Cincinnati. Hicham Arazi, a Moroccan player ranked as high as No. 22, won Casablanca and reached four major quarterfinals. Swiss Marc Rosset won Olympic
singles gold in 1992, the French Open doubles title, and the 2000 AXA Cup. Nag
</item 9>

<item 10>
Michael Venus (tennis)
Michael Venus (born 16 October 1987) is a New Zealand professional tennis player.

 He reached a career high singles ranking of 274 in July 2011, but is much better known as a leading doubles player with a huge serve.

 His highest ranking in this discipline is 12, gained in July 2017.

 He won the final of the 2017 French Open partnering with American Ryan Harrison, and followed that with a runner-up finish in the 2017 US Open mixed doubles
with Chan Hao-ching of Chinese Taipei as his partner.
</item 10>

<item 11>
2017 Apia International Sydney – Women's Doubles
Martina Hingis and Sania Mirza were the defending champions, but chose not to participate together this year.

 Hingis played alongside Coco Vandeweghe, but lost in the quarterfinals to Tímea Babos and Anastasia Pavlyuchenkova.

 Mirza teamed up with Barbora Strýcová, but lost in the final to Babos and Pavlyuchenkova, 4–6, 4–6.
</item 11>

<item 12>
Rossana de los Ríos
Rossana de los Ríos (born 16 September 1975) is a retired professional tennis player from Paraguay.

 She was born in the Paraguayan capital, Asunción, and now lives in Miami, USA, with her daughter Ana Paula Neffa de los Ríos and her husband Gustavo Neffa, a
retired Paraguayan Association football player who played for Boca Juniors.

 Rossana achieved a career high singles ranking of No. 51 on 12 September 2001, and No. 52 in doubles on the Sony Ericsson WTA Tour.

 De los Ríos played doubles with Grand Slam champions such as Maria Sharapova, Svetlana Kuznetsova, Arantxa Sánchez Vicario, as well as Jelena Janković and
Dinara Safina.

 Rossana is also a former world number one Junior player, having won the 1992 Roland Garros Juniors event.

 De los Ríos participated in six editions (1994, 2001, 2002, 2003, 2009 and 2010) of the Australian Open.
</item 12>

<item 13>
2005 BNP Paribas Masters – Doubles
Jonas Björkman and Todd Woodbridge were the defending champions, but did not participate together this year.

 Björkman partnered Max Mirnyi, losing in the first round.

 Woodbridge retired from professional tennis earlier in the year.
</item 13>

<item 14>
At the 1976 Italian Open, Adriano Panatta and Mima Jaušovec won singles; Panatta survived 11 match points in round one. Jan Kodeš and Margaret Court won the
1970 French Open. Vitas Gerulaitis won Wimbledon doubles (1975), the 1977 Australian Open, Italian Opens (1977, 1979), and 1978 WCT Finals; he also won Brussels
(1982), Ocean City (1977
</item 14>

<item 15>
The tennis reports mainly track defending doubles champions who withdrew, split partners, or exited early. Chan Yung-jan and Abigail Spears won the 2009 Korea
Open; Sania Mirza and Mahesh Bhupathi withdrew from the 2010 Australian Open mixed doubles, while defending US Open champions Carly Gullickson and Travis
Parrott lost in round one. Francesca Schiavone won the 2010 French Open and reached world No. 4. Lee Chong Wei and
</item 15>

<item 16>
Marat Safin
Marat Mubinovich Safin (Russian: Мара́т Муби́нович Са́фин ; ] , Tatar: Марат Мөбин улы Сафин "Marat Möbin uğlı Safin" ; born 27 January 1980) is a Russian
politician and retired professional tennis player.

 He achieved the Association of Tennis Professionals (ATP) world No. 1 singles ranking on November 20, 2000.

 Nobody taller than Safin has ever reached his world number-one ranking.

 Safin is the older brother of former world No. 1 WTA player, Dinara Safina.

 They are the first and only brother–sister tandem in tennis history who have both achieved No. 1 rankings.

 On court, Safin was famous for his emotional outbursts and sometimes fiery temper.
</item 16>

<item 17>
2010 Pilot Pen Tennis – Men's Doubles
Julian Knowle and Jürgen Melzer were the defending champions, but Melzer chose not to participate this year.As a result, Knowle partnered with Andy Ram, but
they lost to Robert Lindstedt and Horia Tecău in the semifinals.

 Lindstedt and Tecău went on to win the tournament, after defeating Rohan Bopanna and Aisam-ul-Haq Qureshi in the final 6–4, 7–5.
</item 17>

<item 18>
Jürgen Melzer
Jürgen Melzer (born 22 May 1981 in Vienna) is an Austrian tennis player.

 He reached a career-high singles ranking of world No. 8 in April 2011, and a doubles ranking of world No. 6 in September 2010.

 He is a left-handed tennis player, but is right-handed in everyday life.

 He has a younger brother, Gerald Melzer, with whom he has played doubles in several tournaments.
</item 18>

<item 19>
2010 Australian Open – Mixed Doubles
Sania Mirza and Mahesh Bhupathi were the defending champions.

 They accepted the invitation for the tournament, but withdrew before their match against Carly Gullickson and Bernard Tomic and were replaced by Akgul
Amanmuradova and Rik de Voest.
</item 19>

<item 20>
Jorge Lozano
Jorge Lozano (born 17 May 1963 in San Luis Potosí) is a retired professional tennis player from Mexico.

 He reached his highest doubles ranking of World No. 4 in August 1988.

 His highest singles ranking was World No. 51, achieved the following month.

 During his career, he won two mixed doubles titles at the French Open: in 1990 with Arantxa Sánchez, and in 1988 with Lori McNeil.

 He reached the round of 16 in singles at the 1988 US Open and also the semifinal in doubles that same year.

 Qualified twice for the Doubles Masters at the Royal Albert Hall in London and reached the semifinals in 1988.

 In his career, he won nine doubles titles, but no singles titles.

 He turned professional in 1986, and in his career, he won $U.S.739,424 in prize money.

 He was the first player to be beaten by Pete Sampras in the main draw of a Grand Slam tournament, at the French Open in 1989.
</item 20>
=== END ITEM id=b748c21e64c377dc ===
