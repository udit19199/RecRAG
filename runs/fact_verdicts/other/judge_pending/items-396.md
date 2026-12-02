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

=== ITEM id=0e3c983c96640c1f ===
Gold sentences and facts:
Sentence 0: `` Like a Boss '' is a song written and recorded by comedy hip hop troupe The Lonely Island for their debut studio album Incredibad . The song is a parody of the first official single from Slim Thug 's first album Already Platinum , also named `` Like a Boss '' . The song had multiple versions , including an audio - only that did not have the celebrity interviewer and a clean version that was produced in both audio and video . In 2011 it was also subject to a lawsuit from the producers of the song who claimed they never received proper compensation for their work .
  Fact 0.0: Like a Boss is a song.
  Fact 0.1: Like a Boss was written and recorded by the comedy hip hop troupe The Lonely Island.
  Fact 0.2: The Lonely Island recorded Like a Boss for their debut studio album Incredibad.
  Fact 0.3: Like a Boss is a parody of the first official single from Slim Thug's first album Already Platinum.
  Fact 0.4: The first official single from Slim Thug's first album Already Platinum is also named Like a Boss.
  Fact 0.5: Like a Boss had multiple versions.
  Fact 0.6: One version of Like a Boss was audio-only and did not have the celebrity interviewer.
  Fact 0.7: Like a Boss had a clean version that was produced in both audio and video.
  Fact 0.8: In 2011 Like a Boss was subject to a lawsuit.
  Fact 0.9: The 2011 lawsuit over Like a Boss was from the producers of the song.
  Fact 0.10: The producers of Like a Boss claimed they never received proper compensation for their work.

Retrieved items:
<item 1>
Industrial and organizational psychology
Managers deal with complexity , while leaders deal with initiating and adapting to change . Managers undertake the tasks of planning , budgeting , organizing ,
staffing , controlling and problem solving . In contrast , leaders undertake the tasks of setting a direction or vision , aligning people to shared goals ,
communicating , and motivating . Approaches to studying leadership in I / O psychology can be broadly classified into three categories : Leader - focused
approaches , contingency - focused approaches , and follower - focused approaches . Leader - focused approaches ( edit ) Leader - focused approaches look to
organizational leaders to determine the characteristics of effective leadership . According to the trait approach , more effective leaders possess certain
traits that less effective leaders lack . More recently , this approach is being used to predict leader emergence . The following traits have been identified as
those that predict leader emergence when there is no formal leader : high intelligence , high needs for dominance , high self - motivation , and socially
perceptive . Another leader - focused approached is the behavioral approach which focuses on the behaviors that distinguish effective from ineffective leaders .
There are two categories of leadership behaviors : ( 1 ) consideration ; and ( 2 ) initiating structure .
</item 1>

<item 2>
Like a Boss
Abby Elliott and Bobby Moynihan can be seen in the video as background dancers . Popularity ( edit ) Prior to the release of the video on Saturday Night Live ,
the term `` Like a Boss '' was not often searched for or used in social context . Though it was indeed searched for prior to the release of the video , the term
clearly spiked at release and peaked on Google in April 2009 , hitting a 100 on the Google Trend chart . It has also become popular on social media sites such
as Twitter Tumblr , and Facebook , where it is a popular hashtag to cite a task completed , goal achieved or successful action that someone is proud of doing .
It has also led to parody videos such as `` Like a Bus '' , where a bus is shown flying through traffic and often bad weather conditions with no regard or
slowing for the bad conditions . On 22 October 2012 , `` Like A Boss '' surpassed 100 million views . The video was featured by The Huffington Post , and TV
Guide . Lawsuit ( edit ) In November 2011 a production team from St. Louis filed charges against Andy Samberg and Co. , NBC Universal and Universal Republic
Records .
</item 2>

<item 3>
Like a Boss
Like a Boss - wikipedia Like a Boss Jump to : navigation , search ( hide ) This article has multiple issues . Please help improve it or discuss these issues on
the talk page . ( Learn how and when to remove these template messages ) This article 's lead section does not adequately summarize key points of its contents .
Please consider expanding the lead to provide an accessible overview of all important aspects of the article . Please discuss this issue on the article 's talk
page . ( January 2015 ) This article needs additional citations for verification . Please help improve this article by adding citations to reliable sources .
Unsourced material may be challenged and removed .
</item 3>

<item 4>
Like a Boss
`` ' SNL ' Digital Short : ' Like A Boss ' ( With Video ) '' . The Ripcord . Archived from the original on 11 April 2009 . Retrieved 2014 - 06 - 21 . Jump up ^
`` Google Trends - websearch interest : like a boss - Worldwide , 2004 - present '' . Google Trends . Jump up ^ `` Twitter / search - # likeaboss '' .
Twitter.com . Jump up ^ `` like a boss on Tumblr '' . Tumblr.com . Jump up ^ `` # likeaboss '' . Facebook.com . Jump up ^ `` Like a BUS ! Playlist '' .
Youtube.com . Jump up ^ `` Like A Boss : SNL Digital Short ( VIDEO ) '' . The Huffington Post . 6 May 2009 . Retrieved 2014 - 06 - 23 . Jump up ^ DiNunno , Gina
. `` Today 's News : Our Take - Seth Rogen and Andy Samberg in SNL Digital Short `` Like a Boss '' `` . TV Guide.com . Retrieved 23 June 2014 .
</item 4>

<item 5>
Like a Boss
In 2011 it was also subject to a lawsuit from the producers of the song who claimed they never received proper compensation for their work . Contents ( hide ) 1
Song 2 Video 3 Popularity 4 Lawsuit 5 Censorship 6 References 7 External links Song ( edit ) `` Like a Boss '' premiered as a Saturday Night Live Digital Short
on April 4 , 2009 . In the song , Andy Samberg is a businessman , evidently in middle management , having a performance review . The reviewer asks him to
describe the things he does in an average day , and does so for the remainder of the song in his trademark aggressive style while repeating the lyric `` like a
boss '' after every activity . He first lists activities which are fairly mundane , such as communicating to bigger bosses in corporate headquarters , approving
memorandums , remembering birthdays , leading a workshop , and promoting synergy . However , the song takes a foul turn after he mentions his female subordinate
Deborah , whom he repeatedly pursues , rejecting him , causing him to `` swallow sadness '' , face a sexual harassment lawsuit and be passed up for a promotion
.
</item 5>

<item 6>
Objects in mirror are closer than they appear
In popular culture ( edit ) Despite its origin as a utilitarian safety warning , the phrase has become a well known catch phrase that has been used for many
other purposes . Some of them are : Objects in the Mirror Are Closer Than They Appear , the 2000 debut album of rap rock group Confrontation Camp . Objects in
the Mirror Are Closer Than They Appear , a 1993 album by Nancy Moran Objects in Mirror Are Closer Than They Appear , a 2005 album by Jozef van Wissem . Objects
in Mirror Are Closer Than They Appear , a 1995 novel by Katharine Weber . Showing an approach of a Tyrannosaurus rex in the film Jurassic Park , which was
parodied in Toy Story 2 . A Far Side cartoon by Gary Larson in which the side mirror showed a very large eyeball . A reference in Ace Ventura : Pet Detective ,
in which a pejorative term replaces `` objects . '' `` Objects in the Rear View Mirror May Appear Closer than They Are , '' a 1994 song performed by Meat Loaf
and written by Jim Steinman - the opposite of the safety warning .
</item 6>

<item 7>
Industrial and organizational psychology
For instance , an employee who sabotages another employee 's work may do so because of lax supervision ( environment ) and underlying psychopathology ( person )
that work in concert to result in the counterproductive behavior . There is evidence that an emotional response ( e.g. , anger ) to job stress ( e.g. , unfair
treatment ) can motivate CWBs . The forms of counterproductive behavior with the most empirical examination are ineffective job performance , absenteeism , job
turnover , and accidents . Less common but potentially more detrimental forms of counterproductive behavior have also been investigated including violence and
sexual harassment . Leadership ( edit ) Main article : Leadership In I / O psychology , leadership can be defined as a process of influencing others to agree on
a shared purpose , and to work towards shared objectives . A distinction should be made between leadership and management . Managers process administrative
tasks and organize work environments . Although leaders may be required to undertake managerial duties as well , leaders typically focus on inspiring followers
and creating a shared organizational culture and values . Managers deal with complexity , while leaders deal with initiating and adapting to change .
</item 7>

<item 8>
Like a Boss
Unsourced material may be challenged and removed . ( February 2011 ) ( Learn how and when to remove this template message ) ( Learn how and when to remove this
template message ) `` Like a Boss '' Song by The Lonely Island featuring Seth Rogen from the album Incredibad Recorded 2008 Genre Comedy hip hop Length 1 : 46
Label Universal Republic Records Songwriter ( s ) Andy Samberg , Akiva Schaffer , Jorma Taccone , A. Banks Producer ( s ) Rick tha Rular Incredibad track
listing `` Shrooms ( skit ) '' ( 9 ) `` Like a Boss '' ( 10 ) `` We Like Sportz '' ( 11 ) `` Like a Boss '' is a song written and recorded by comedy hip hop
troupe The Lonely Island for their debut studio album Incredibad . The song is a parody of the first official single from Slim Thug 's first album Already
Platinum , also named `` Like a Boss '' . The song had multiple versions , including an audio - only that did not have the celebrity interviewer and a clean
version that was produced in both audio and video .
</item 8>

<item 9>
Like a Boss
Banks , however , claims that he has yet to see any sort of a royalty for the song . Another track from the duo was later featured on the band 's 2011 album
Turtleneck & Chain in the song `` Shy Ronnie 2 : Ronnie & Clyde . '' Censorship ( edit ) This section does not cite any sources . Please help improve this
section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2015 ) ( Learn how and when to remove this
template message ) On the NBC version of this digital short , the part where Andy has a gun in his mouth and whines , `` Oh fuck , man , I ca n't fuckin ' do it
. Shit ! '' had the shot of Andy with the gun in his mouth shortened and redubbed the line to , `` Oh crap , man , I ca n't effin ' do it . Ugh ! ! ''
References ( edit ) Jump up ^ Van Dril , Eric ( 5 April 2009 ) . `` ' SNL ' Digital Short : ' Like A Boss ' ( With Video ) '' .
</item 9>

<item 10>
Like a Boss
The ensuing depression leads to him binge drinking vodka and defecating on Deborah 's desk . The activities Samberg 's character describes become more and more
bizarre , such as calling a sex line , `` cry ( ing ) deeply '' , demanding a refund , attempting suicide with a gun only to back out in fear , vomiting on
Deborah 's desk , jumping out of a window , `` suck ( ing ) a dude 's dick '' , purchasing cocaine , crashing his car , `` suck ( ing ) his own dick , '' eating
chicken strips , castrating himself , blacking out in a sewer , meeting a giant fish which he evidently `` fucks its brains out '' , turning into a jet , ``
bombing the Russians '' , crashing into the sun , and finally dying . Everything described is done `` like a boss . '' It ends with the reviewer trying to
confirm some of the more bizarre events with Samberg , who confirms that he does daily chop off his testicles and die , but denies ever having said he fellates
himself . While Samberg then keeps repeating the words `` I 'm the boss , '' the reviewer leaves the room , understandably annoyed and disgusted .
</item 10>

<item 11>
Industrial and organizational psychology
If the leader understands their followers , they can inspire subordinates by cultivating a personal connection and leading them to share in the vision and goals
of the team . Although there has been a limited amount of research conducted on these theories , they are sure to receive continued attention as the field of I
/ O psychology matures . Follower - focused approaches ( edit ) Follower - focused approaches look at the processes by which leaders motivate followers , and
lead teams to achieve shared goals . Understandably , the area of leadership motivation draws heavily from the abundant research literature in the domain of
motivation in I / O psychology . Because leaders are held responsible for their followers ' ability to achieve the organization 's goals , their ability to
motivate their followers is a critical factor of leadership effectiveness . Similarly , the area of team leadership draws heavily from the research in teams and
team effectiveness in I / O psychology . Because organizational employees are frequently structured in the form of teams , leaders need to be aware of the
potential benefits and pitfalls of working in teams , how teams develop , how to satisfy team members ' needs , and ultimately how to bring about team
effectiveness and performance .
</item 11>

<item 12>
Industrial and organizational psychology
Contingency - focused approaches ( edit ) Of the 3 approaches to leadership , contingency - focused approaches have been the most prevalent over the past 30
years . Contingency - focused theories base a leader 's effectiveness on their ability to assess a situation and adapt their behavior accordingly . These
theories assume that an effective leader can accurately `` read '' a situation and skillfully employ a leadership style that meets the needs of the individuals
involved and the task at hand . A brief introduction to the most prominent contingency - focused theories will follow . Fiedler 's Contingency Theory holds that
a leader 's effectiveness depends on the interaction between their characteristics and the characteristics of the situation . Path -- Goal Theory asserts that
the role of the leader is to help his or her subordinates achieve their goals . To effectively do this , leaders must skillfully select from four different
leadership styles to meet the situational factors . The situational factors are a product of the characteristics of subordinates and the characteristics of the
environment . The Leader - Member Exchange ( LMX ) Model focuses on how leader -- subordinate relationships develop .
</item 12>

<item 13>
Like a Boss
TV Guide.com . Retrieved 23 June 2014 . Jump up ^ Kaufman , Gill . `` ' SNL , ' Andy Samberg Sued By Producers over ' Like A Boss ' - MTV '' . MTV News .
Retrieved 11 July 2014 . External links ( edit ) Beard , Lanford ( November 8 , 2011 ) . `` NBC , Andy Samberg sued for copyright infringement '' .
Entertainment Weekly . Retrieved November 8 , 2011 . Original video : `` Like a Boss '' on YouTube Censored video : `` Like a Boss - Clean Version '' on YouTube
Video and Song Lyrics : `` Like a Boss '' Lonely Island 's Song Page : `` Like a Boss '' ( hide ) The Lonely Island Andy Samberg Akiva Schaffer Jorma Taccone
Discography Studio albums Incredibad Turtleneck & Chain The Wack Album Popstar : Never Stop Never Stopping Singles `` Dick in a Box '' `` Jizz in My Pants '' ``
I 'm on a Boat '' `` I Just Had Sex '' `` The Creep '' `` We 're Back ! ''
</item 13>

<item 14>
Like a Boss
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 14>

<item 15>
Like a Boss
Louis filed charges against Andy Samberg and Co. , NBC Universal and Universal Republic Records . At the root of the suit was the claim that Monique `` Foxx
StarStrukk '' Hines and Aleric `` Rick Tha Rular '' Banks submitted the audio track for `` Like a Boss '' along with the audio track that would become another
hit for The Lonely Island , `` Shy Ronnie '' . The duo claimed that , through a mutual connection in 2008 , they knew Samberg and submitted their tracks for
inclusion in the upcoming debut album , Incredibad . The Lonely Island then recorded their own lyrics on top of the audio track to create the songs . The duo
from StarStrukk productions claimed that they were never compensated properly for their work , both in money and recognition / notoriety . Banks claimed that
originally he signed an agreement giving him a 50 % ownership of the song , given his position as writer and producer . According to his lawsuit , he received a
response from Universal Music Group that gave him only a 25 % interest in `` Like a Boss . ''
</item 15>

<item 16>
Industrial and organizational psychology
Behaviors associated with the category of consideration include showing subordinates they are valued and that the leader cares about them . An example of a
consideration behavior is showing compassion when problems arise in or out of the office . Behaviors associated with the category of initiating structure
include facilitating the task performance of groups . One example of an initiating structure behavior is meeting one - on - one with subordinates to explain
expectations and goals . The final leader - focused approach is power and influence . To be most effective a leader should be able to influence others to behave
in ways that are in line with the organization 's mission and goals . How influential a leader can be depends on their social power or their potential to
influence their subordinates . There are six bases of power : coercive power , reward power , legitimate power , expert power , referent power , and
informational power . A leader can use several different tactics to influence others within an organization . These common tactics include : rational persuasion
, inspirational appeal , consultation , ingratiation , exchange , personal appeal , coalition , legitimating , and pressure .
</item 16>

<item 17>
Like a Boss
The video ends with the giant fish delivering the final words `` like a boss . '' Video ( edit ) The video features Seth Rogen , recording over the vocals done
by Akiva Schaffer on the single. The video adds additional visuals not included with the words of the song . It ends with Samberg 's tombstone being shown (
which has the epitaph `` He was da Best '' ) , and a skeptical Rogen trying to confirm some of the more bizarre events with Samberg . The `` bomb the Russians
'' part shows Samberg attacking St. Basil 's Cathedral . The video features brief cameo appearances from Saturday Night Live writer John Mulaney as the worker
that Samberg micromanages , Casey Wilson as the woman giving Samberg the memo , Kristen Wiig as Samberg 's office crush Debra , Jason Sudeikis as Samberg 's
boss and Bill Hader as the man on whom Samberg performs fellatio . It also features Jorma Taccone as the man giving him the lawsuit , and Akiva Schaffer selling
him the gun . Abby Elliott and Bobby Moynihan can be seen in the video as background dancers .
</item 17>

<item 18>
Like a Boss
`` Jack Sparrow '' `` 3 - Way ( The Golden Rule ) '' `` YOLO '' `` Spring Break Anthem '' `` Hugs '' Other songs `` Lazy Sunday '' `` Like a Boss '' `` Cool
Guys Do n't Look at Explosions '' `` Everything Is Awesome '' Film Hot Rod ( 2007 ) Popstar : Never Stop Never Stopping ( 2016 ) Television SNL Digital Shorts
Party Over Here Book Retrieved from `` https://en.wikipedia.org/w/index.php?title=Like_a_Boss&oldid=816720124 '' Categories : The Lonely Island songs 2009
singles Saturday Night Live sketches Comedy rap songs Hidden categories : Wikipedia introduction cleanup from January 2015 All pages needing cleanup Articles
covered by WikiProject Wikify from January 2015 All articles covered by WikiProject Wikify Articles needing additional references from February 2011 All
articles needing additional references Articles with multiple maintenance issues Articles with hAudio microformats Articles needing additional references from
January 2015 Talk Contents About Wikipedia Nederlands Simple English Edit links This page was last edited on 23 December 2017 , at 06 : 20 . Text is available
under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 18>

<item 19>
Culture of Australia
The value of mateship is sourced in the difficulty of subduing the land . Unlike other cultures based on a nurturing landscape that they seek to protect from
others , Australian settlers experienced great hardship and had to support each other in order to survive . The battle against the elements led to the nickname
of a member of Australia 's working class being the `` Aussie battler '' . An aspect of the mateship culture on language is that Australians have a propensity
for the diminutive forms of names e.g. Hargrave → Hargie ; Wilkinson → Wilko ; John → Johnno ; David → Davo ; Hogan → Hoges ; James → Jimmy → Jim → Jimbo . This
is a display of affection and acceptance rather than belittlement . One result of the prevalence of the `` mateship '' culture is that Australian society is
stringently anti-hierarchical . Australians are expected to behave with humility and not think of themselves as better than their peers . Any disloyalty to
their `` mates '' is treated harshly , and is known as the tall poppy syndrome , where people who grow greater than their peers are harshly criticised as being
narcissistic , or `` up themselves '' .
</item 19>

<item 20>
Industrial and organizational psychology
The Leader - Member Exchange ( LMX ) Model focuses on how leader -- subordinate relationships develop . Generally speaking , when a subordinate performs well or
when there are positive exchanges between a leader and a subordinate , their relationship is strengthened , performance and job satisfaction are enhanced , and
the subordinate will feel more commitment to the leader and the organization as a whole . Vroom - Yetton - Jago Model focuses on decision making with respect to
a feasibility set which is composed of the situational attributes . In addition to the contingency - focused approaches mentioned , there has been a high degree
of interest paid to three novel approaches that have recently emerged . The first is transformational leadership , which posits that there are certain
leadership traits that inspire subordinates to perform beyond their capabilities . The second is transactional leadership , which is most concerned with keeping
subordinates in - line with deadlines and organizational policy . This type of leader fills more of a managerial role and lacks qualities necessary to inspire
subordinates and induce meaningful change . And the third is authentic leadership which is centered around empathy and a leader 's values or character .
</item 20>
=== END ITEM id=0e3c983c96640c1f ===

=== ITEM id=8bb3cb2a3188d78f ===
Gold sentences and facts:
Sentence 0: Diary of a Wimpy Kid : The Getaway Author Jeff Kinney Country United States Language English Series Diary of a Wimpy Kid Genre Children 's novel Graphic Novel Publisher Amulet Books ( US ) Puffin Books ( UK ) Publication date November 7 , 2017 ( Worldwide ) Media type Print ( hardcover ) Pages 217 story pages ( 224 altogether ) ISBN 978 - 1 - 4197 - 2545 - 6 Preceded by Double Down
  Fact 0.0: The title is Diary of a Wimpy Kid: The Getaway.
  Fact 0.1: The author is Jeff Kinney.
  Fact 0.2: The country is United States.
  Fact 0.3: The language is English.
  Fact 0.4: The series is Diary of a Wimpy Kid.
  Fact 0.5: The genres are children's novel and graphic novel.
  Fact 0.6: The publisher is Amulet Books (US).
  Fact 0.7: The publisher is Puffin Books (UK).
  Fact 0.8: The publication date is November 7, 2017 (worldwide).
  Fact 0.9: The media type is print (hardcover).
  Fact 0.10: The book has 217 story pages, 224 altogether.
  Fact 0.11: The ISBN is 978-1-4197-2545-6.
  Fact 0.12: It is preceded by Double Down.

Retrieved items:
<item 1>
Diary of a Wimpy Kid: The Getaway
wikipedia.org/w/index.php?title=Diary_of_a_Wimpy_Kid:_The_Getaway&oldid=822122965 '' Categories : Diary of a Wimpy Kid ( series ) Hidden categories : Articles
to be expanded from August 2016 All articles to be expanded Articles needing additional references from December 2017 All articles needing additional references
Wikipedia introduction cleanup from December 2017 All pages needing cleanup Articles covered by WikiProject Wikify from December 2017 All articles covered by
WikiProject Wikify Articles with too few wikilinks from December 2017 All articles with too few wikilinks Articles with multiple maintenance issues Pages to
import images to Wikidata All articles with unsourced statements Articles with unsourced statements from December 2017 Talk Contents About Wikipedia Add links
This page was last edited on 24 January 2018 , at 14 : 44 . About Wikipedia
</item 1>

<item 2>
Diary of a Wimpy Kid: The Getaway
The next day , Greg uses the shower which is outside . As he puts on his slipper , a giant spider falls out . Greg has an intense fear of spiders . As a result
, he calls room service , but the lady who answers says that there is a do not disturb sign on the door knob . The lady says he has to order food for someone to
come . The waiter who arrives also is scared of spiders . Eventually , they manage to trap the spider and flush it down the toilet . The family heads to the
beach without Frank as he is still at the suite . He returns , however and reveals that he found the same spider that Greg attempted to flush away on the toilet
seat . Manny develops an obsession with collecting sea creatures in his bucket so he can have them as pets . Unfortunately , he is upset by Susan when she
returns them , so they go to the activities . Before this , they have to find Rodrick , who has been in the teen zone helping a girl get her lip ring out of the
volleyball net .
</item 2>

<item 3>
The Sea of Monsters
In March 2012 , Nathan Fillion joined the cast as Hermes and Anthony Head , replacing Pierce Brosnan , as Chiron . In April 2012 , Paloma Kwiatkowski was cast
as Thalia and The Hunger Games star Leven Rambin has been cast as Clarisse La Rue . It was announced on May 8 , 2012 that the film had moved up to March 15 ,
2013 . But later it was postponed for an August 16 , 2013 release . Fox decided on a final release date for August 7 , 2013 . Logan Lerman returned as Percy
Jackson in the movie . Jake Abel also returned to the role of Luke Castellan . On January 2012 The Secret Circle star Grey Damon was cast as Chris Rodriguez .
According to Alexandra Daddario , the film would be more similar to the book than the first film . Graphic novel ( edit ) The Sea of Monsters has been published
as a graphic novel . Sequel ( edit ) Main article : Percy Jackson and the Titan 's Curse The novel was followed by The Titan 's Curse , released on May 1 , 2007
.
</item 3>

<item 4>
Diary of a Wimpy Kid (book series)
2016 ) Diary of a Wimpy Kid : The Getaway ( November 7 , 2017 ) Characters ( edit ) Main article : List of Diary of a Wimpy Kid characters Greg Heffley is a
wimpy student , who is the main character and narrator of the series . Rowley Jefferson is Greg 's childish best friend . Rodrick Heffley is Greg and Manny 's
older brother , who is rude , and the drummer in his self - titled band , Löded Diper . He usually is noted for playing tricks on Greg . Manny Heffley is Greg
and Rodrick 's spoiled younger brother , who is known to be a tattletale . Susan Heffley is Greg 's mother . She often embarrasses Greg . Frank Heffley is Greg
's father . He always wants Greg to do sports and `` to become a man , '' and does n't like giving up . Gramma is Greg 's grandmother on his mother 's side .
Fregley is Greg 's weird neighbor and classmate .
</item 4>

<item 5>
Diary of a Wimpy Kid (book series)
But with the Heffleys , you know what to expect from this disaster . 10 Old School November 3 , 2015 ISBN 978 - 1 - 4197 - 1701 - 7 The neighborhood is going to
cut electricity for the weekend , and as the family 's car has a fender bender , it forces Greg to go to the farm trip . Will Greg survive the electricity -
free days ? 11 Double Down November 1 , 2016 ISBN 978 - 1 - 4197 - 2344 - 5 Greg 's mom wants him to do something else than video games , so he makes a movie in
collaboration with Rowley and joins the music program . 12 The Getaway November 7 , 2017 ISBN 978 - 1 - 4197 - 2545 - 6 Instead of celebrating the holidays at
home , Greg and his family head on a tropical vacation to a resort . But what first starts as an relaxing trip , later turns into a Christmas nightmare . Will
Greg be able to turn this vacation around ?
</item 5>

<item 6>
Diary of a Wimpy Kid: The Getaway
Because the pool workers could n't find the jellyfish , they have to drain the pool . They escape in the commotion , and notice Rodrick is n't there . He had
been left in the sea where they went scuba diving and had extreme sunburn . They return to the suite and decide to spend their last few days outdoors . The next
day , Greg goes to the tennis court in hopes of learning how to play tennis . Unfortunately , it was just a cage full of children with a ball machine and tennis
balls . It turns into a free - for - all , which stops suddenly when a kid recognizes Greg as the family who brought a box jellyfish to the poolside . He tries
to tell them that it was Manny 's fault , but they throw tennis balls at him . He quickly escapes the cage and goes back to the suite with his family . They
were out of things to do and want to leave the resort early ; however , Frank refuses to leave until he gets a decent meal . Manny discovers that the suitcase
they got on mistake fell and broke and also has the clothes they need to get in the clubhouse .
</item 6>

<item 7>
Diary of a Wimpy Kid: The Getaway
Diary of a Wimpy Kid : the Getaway - wikipedia Diary of a Wimpy Kid : the Getaway Jump to : navigation , search ( hide ) This article has multiple issues .
Please help improve it or discuss these issues on the talk page . ( Learn how and when to remove these template messages ) This article consists almost entirely
of a plot summary . It should be expanded to provide more balanced coverage that includes real - world context . Please edit the article to focus on discussing
the work rather than merely reiterating the plot . ( August 2016 ) ( Learn how and when to remove this template message ) This article needs additional
citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . (
December 2017 ) ( Learn how and when to remove this template message ) This article 's lead section does not adequately summarize key points of its contents .
Please consider expanding the lead to provide an accessible overview of all important aspects of the article . Please discuss this issue on the article 's talk
page .
</item 7>

<item 8>
Diary of a Wimpy Kid (book series)
The New York Times . Retrieved August 10 , 2015 . Jump up ^ `` USA Today : Best - Selling Books Database '' . USA Today . April 21 , 2011 . Retrieved May 7 ,
2011 . Jump up ^ `` Read the new Diary of a Wimpy Kid : The Getaway before anyone else '' . Jump up ^ `` Diary of a Wimpy Kid author Jeff Kinney is coming to
Bath and tickets are on sale today '' . Jump up ^ `` THE GETAWAY TAKES OFF ON NOVEMBER 7 , 2017 '' . Jump up ^ `` Release Date Revealed for Wimpy Kid No. 5 '' .
Publishers Weekly . May 20 , 2010 . Retrieved May 7 , 2011 . Jump up ^ Lewis , Andy ( June 27 , 2011 ) . `` Inside ' Diary of a Wimpy Kid 's ' $500 Million
Franchise '' . The Hollywood Reporter . Retrieved December 3 , 2015 .
</item 8>

<item 9>
Diary of a Wimpy Kid: The Getaway
They each wear some of the clothes in there ; they first head to the clubhouse , and then the putting green for golf . However , they are spotted by a security
guard , who escorts them out of the green . A family had reported them for wearing their missing clothes . They attempted a failed getaway with a golf cart ,
and are ultimately sent back to the hotel to return the clothes . They were also ejected from the hotel for theft , so they were forced to stay overnight at the
airport hotel . The next day , Susan refuses to leave the resort to leave on a high note . So they sneak in . They skip the pool and then find Rodrick 's
girlfriend with a man named Rodrigo . They go back to the beach , and scavenge for food by distracting others and then eating their food . They go to take one
more photo , but are spotted by the family who they took clothes from . The Heffleys try to escape the resort . Greg heads for the beach and windsurfs away . He
gets stuck in the dolphin swimming area , but is chased back to shore by security .
</item 9>

<item 10>
Diary of a Wimpy Kid: The Getaway
They first try the banana boat , but this is ruined when a kid using a water trampoline lands on and bursts their float . They get hungry , so they go to the
golf clubhouse which turns them down as they are not following the dress code . They go to the swim - up bar , and learn of a monkey which has been returning
there for drinks every day . They are chased away when Manny finds the TV remote , changes the channel to his favorite cartoons , and throws the remote in the
water . Greg goes to the arcade , and the family regroup later to find Rodrick . The same girl he helped earlier is now his girlfriend . In the evening , they
go to the beach bonfire and go to see turtles hatching . Just as they are prepared to leave , they begin to hatch , but they lose their way to the sea as people
are using the flashes on their phones to take photos . The next day , Susan goes to the spa and Frank goes to the gym . Rodrick then goes back to the teen zone
.
</item 10>

<item 11>
Diary of a Wimpy Kid: The Getaway
Waterstones.com . Retrieved 10 December 2017 . ( hide ) The Diary of a Wimpy Kid series by Jeff Kinney Novels Diary of a Wimpy Kid Rodrick Rules The Last Straw
Dog Days The Ugly Truth Cabin Fever The Third Wheel Hard Luck The Long Haul Old School Double Down The Getaway Characters Greg Heffley Film series Diary of a
Wimpy Kid Rodrick Rules Dog Days The Long Haul Retrieved from `` https://en.wikipedia.org/w/index.
</item 11>

<item 12>
Diary of a Wimpy Kid: The Getaway
They enter the line for security , but a child unclips a barrier separating the lines , and everybody gets scrambled . They go through security and are delayed
again by somebody who has to remove all of his piercings . Manny then gets his toy stuck in an escalator , delaying them more . As a result , the family panic ,
grab some luggage and dash to the gate . It turns out their flight is delayed . Greg goes to dry his sock but destroys it while doing so . He hears that the
flight is overbooked , and tries to stop his family boarding in exchange of a hotel stay and $300 ( soon $500 ) , but is stopped by Susan . A replacement crew
for the plane is required and they finally board . Greg is first impressed by the plane 's first class seats before he discovers that he has to sit in economy .
However , Frank collected enough air miles because of his business trips to sit in first class . In economy , Mom , Rodrick , and Manny are seated in the right
row . Greg finds out he has three seats to himself , until a couple with a baby arrives late on board .
</item 12>

<item 13>
Diary of a Wimpy Kid: The Getaway
The couple sit on either side of him with their baby . Greg becomes paranoid when he watches the plane 's safety video and begins to ask questions about
unfortunate events . Greg is very aggravated of the other passengers because most are n't watching the safety video . Mid flight , he feels boxed in when the
people in front recline and the person behind slides his feet on Greg 's armrest . Greg tries to recline his chair too but when he asks the flight attendant how
, he learns that he ca n't because the row behind him is an emergency exit . He tries to swap seats with Frank but Rodrick beats him to it . He stays in the
bathroom because the couple 's baby started to get annoying , but then he returns to his seat after experiencing turbulence . He somehow was able to sleep for
the rest of the flight . As they land on Christmas Day , Greg begins to understand why the family came there . They touch down and began to head to the resort ,
Isla de Corales . He is even excited by the activities the resort offer which he sees on the bus .
</item 13>

<item 14>
Diary of a Wimpy Kid: The Getaway
He is even excited by the activities the resort offer which he sees on the bus . However , Frank and Susan are disappointed that the resort has since changed ,
and it is now split with a family side ( the Mild Side ) and a couple side ( the Wild Side ) . The family also discovers that they got the wrong luggage that is
locked , and their luggage was sent back home . They only have the clothes they put in their carry on luggage . They attempt to buy some new clothes , but Frank
wo n't buy them as they are too expensive . The family goes to explore the resort and end up at the pool . The Director of Fun shows up , however , and gets
everybody moving . Greg is forced to take part in two games . After this , Greg sees an iguana by the pool and is worried , so the family goes to get some lunch
. Greg and his family try to eat outside ; however , too many birds and bugs keep ruining their meals . Frank contracts a stomach bug from his water , so they
head back to the suite . The next day , Greg uses the shower which is outside .
</item 14>

<item 15>
Diary of a Wimpy Kid: The Getaway
The book was unveiled during the 2017 Diary of a Wimpy Kid Virtually Live Event which was live streamed via YouTube as part of the 10th anniversary of the first
book . The book was published and released on November 7 , 2017 . Contents ( hide ) 1 Plot 2 Release date 3 Reception 4 References Plot ( edit ) After many
frustrations , Greg Heffley 's parents decide to skip Christmas and travel by plane to Isla De Corales , the hotel they stayed at while on their honeymoon much
to Greg 's dismay . On Christmas Eve they drive to the airport , but are delayed by a series of mishaps . They encounter holiday traffic but arrive at the
airport . As they fail to unload in time at the drop off zone , Frank and Greg have to return later with the luggage . Greg steps in a slush puddle and they end
up missing the shuttle . In the airport , the family 's suitcases are too heavy , so they stuff some clothes into their carry on baggage .
</item 15>

<item 16>
Diary of a Wimpy Kid: The Getaway
Rodrick then goes back to the teen zone . Greg takes Manny to the Toddler 's Cabana , but Manny gets out of going there because he is not potty trained . He
puts Manny in the pool , but has to get him out again later . Susan booked a charter cruise for the whole family due in thirty minutes . On the cruise ( which
turns out to be a regular boat ) , the captain offers them to go scuba diving . Greg is freaked out by all of the deadly animals , including the venomous box
jellyfish , and only stays in for one photo . As he surfaces , he swallows a big gulp of water . He thinks a seahorse was in there too : so they return to the
resort to see a doctor . Frank and Susan were both seasick , so they just return to the poolside . They see the Director of Fun , who keeps circling their chair
, but suddenly stops at a plastic bag in Manny 's bucket . It is actually a box jellyfish which Manny smuggled from the scuba diving , in which the Director of
Fun launches it back into the pool in fear .
</item 16>

<item 17>
Diary of a Wimpy Kid (book series)
Musical ( edit ) A musical titled Diary of a Wimpy Kid : The Musical is being produced by the Children 's Theatre Company . References ( edit ) Jump up ^ Browne
, David ( March 20 , 2011 ) . `` All about Jeff Kinney '' . Parade . Retrieved December 27 , 2011 . Jump up ^ `` Ten years ago , Jeff Kinney created a new kind
of comic hero '' . The Washington Post . Associated Press . April 26 , 2017 . Retrieved April 27 , 2017 . Abrams Books said the 12th book , coming November 7 ,
will be called `` Diary of a Wimpy Kid : The Getaway . '' Jump up ^ Kinney , Jeff ( April 2007 ) . Diary of a Wimpy Kid : Greg Heffley 's journal . Diary of a
Wimpy Kid . Amulet Books . ISBN 0 - 8109 - 9313 - 9 .
</item 17>

<item 18>
Diary of a Wimpy Kid: The Getaway
Release date ( edit ) The Getaway is the 12th book in the series , and was released everywhere except Canada and China on November 7 , 2017 . Reception ( edit )
A week since its release , it has received 4.5 / 5 stars on Waterstones with 786 reviews . References ( edit ) Jump up ^ Wimpy Kid ( 27 April 2017 ) . `` Wimpy
Kid LIVE Special 10th Anniversary Presentation and Cover Reveal of Book 12 ! '' . YouTube . Retrieved 10 December 2017 . Jump up ^ `` Cover Of New Diary Of A
Wimpy Kid Book Revealed By Jeff Kinney To Fans Worldwide At Live streamed Carnegie Hall Event Hosted By ABRAMS '' . Tristateupdate.com . Retrieved 10 December
2017 . Jump up ^ `` Diary of a Wimpy Kid : The Getaway by Jeff Kinney -- Waterstones '' . Waterstones.com . Retrieved 10 December 2017 .
</item 18>

<item 19>
Diary of a Wimpy Kid: The Getaway
Please discuss this issue on the article 's talk page . ( December 2017 ) This article needs more links to other articles to help integrate it into the
encyclopedia . Please help improve this article by adding links that are relevant to the context within the existing text . ( December 2017 ) ( Learn how and
when to remove this template message ) ( Learn how and when to remove this template message ) Diary of a Wimpy Kid : The Getaway Author Jeff Kinney Country
United States Language English Series Diary of a Wimpy Kid Genre Children 's novel Graphic Novel Publisher Amulet Books ( US ) Puffin Books ( UK ) Publication
date November 7 , 2017 ( Worldwide ) Media type Print ( hardcover ) Pages 217 story pages ( 224 altogether ) ISBN 978 - 1 - 4197 - 2545 - 6 Preceded by Double
Down Diary of a Wimpy Kid : The Getaway is the twelfth book in the Diary of a Wimpy Kid series by Jeff Kinney .
</item 19>

<item 20>
Diary of a Wimpy Kid (book series)
Diary of a Wimpy Kid Diary of a Wimpy Kid : Rodrick Rules Diary of a Wimpy Kid : The Last Straw Diary of a Wimpy Kid : Dog Days Diary of a Wimpy Kid : The Ugly
Truth Diary of a Wimpy Kid : Cabin Fever Diary of a Wimpy Kid : The Third Wheel Diary of a Wimpy Kid : Hard Luck Diary of a Wimpy Kid : The Long Haul Diary of a
Wimpy Kid : Old School Diary of a Wimpy Kid : Double Down Diary of a Wimpy Kid : The Getaway Author Jeff Kinney Country United States Language English Genre
Realistic fiction Publisher Scholastic Publishing / Amulet Books / Puffin Books Published April 1 , 2007 -- present Media type Print ( hardback & paperback )
Audiobook E-book Diary of a Wimpy Kid is a series of fiction books written by the American author and cartoonist Jeff Kinney . All the main books are the
journals of the main character , Greg Heffley .
</item 20>
=== END ITEM id=8bb3cb2a3188d78f ===

=== ITEM id=fafabc0551267897 ===
Gold sentences and facts:
Sentence 0: India and Pakistan acquired independence in 1947 , but Governors - General continued to be appointed over each nation until republican constitutions were written . Louis Mountbatten , 1st Earl Mountbatten of Burma remained Governor - General of India for some time after independence , but the two nations were otherwise headed by native Governors - General . India became a secular republic in 1950 ; Pakistan became an Islamic one in 1956 .
  Fact 0.0: India and Pakistan gained independence in 1947.
  Fact 0.1: Governors-General continued to be appointed over each nation after 1947 until republican constitutions were written.
  Fact 0.2: Louis Mountbatten, 1st Earl Mountbatten of Burma, remained Governor-General of India for some time after independence.
  Fact 0.3: The two nations were otherwise headed by native Governors-General.
  Fact 0.4: India became a secular republic in 1950.
  Fact 0.5: Pakistan became an Islamic republic in 1956.

Retrieved items:
<item 1>
Governor-General of India
Throughout the British administration , Governors - General retreated to the Viceregal Lodge ( Rashtrapati Niwas ) at Shimla each summer to escape the heat ,
and the government of India moved with them . The Viceregal Lodge now houses the Indian Institute of Advanced Study . Insignia ( edit ) See also : Star of India
( flag ) Badge of the Governor - General ( 1885 -- 1947 ) Standard of the Governor - General ( 1885 -- 1947 ) Standard of the Governor - General ( 1947 -- 50 )
See also ( edit ) India portal Pakistan portal United Kingdom portal Politics portal List of governors - general of India Commander - in - Chief , India British
Empire Emperor of India Indian independence movement Council of India British Raj Secretary of State for India India Office Indian Civil Service Partition of
India History of Bangladesh History of India History of Pakistan References ( edit ) Jump up ^ The term British India is mistakenly used to mean the same as the
British Indian Empire , which included both the provinces and the Native States . Jump up ^ `` Imperial Impressions '' . Hindustan Times . 20 July 2011 .
</item 1>

<item 2>
Governor-General of India
The Chamber of Princes was an institution established in 1920 by a Royal Proclamation of King - Emperor George V to provide a forum in which the princely rulers
could voice their needs and aspirations to the government . The chamber usually met only once a year , with the Viceroy presiding , but it appointed a Standing
Committee , which met more often . Upon independence in August 1947 , the title of Viceroy was abolished . The representative of the British Sovereign became
known once again as the Governor - General . C. Rajagopalachari became the only Indian Governor - General . However , once India acquired independence , the
Governor - General 's role became almost entirely ceremonial , with power being exercised on a day - to - day basis by the Indian cabinet . After the nation
became a republic in 1950 , the President of India continued to perform the same functions .
</item 2>

<item 3>
Governor-General of India
Most Governors - General and Viceroys were peers . Frequently , a Viceroy who was already a peer would be granted a peerage of higher rank , as with the
granting of a marquessate to Lord Reading and an earldom and later a marquessate to Freeman Freeman - Thomas . Of those Viceroys who were not peers , Sir John
Shore was a baronet , and Lord William Bentinck was entitled to the courtesy title ' Lord ' because he was the son of a Duke . Only the first and last Governors
- General -- Warren Hastings and Chakravarti Rajagopalachari -- as well as some provisional Governors - General , had no honorific titles at all . Flag ( edit )
Flag of the Governor General of India ( 1947 -- 50 ) From around 1885 , the Viceroy of India was allowed to fly a Union Flag augmented in the centre with the '
Star of India ' surmounted by a Crown . This flag was not the Viceroy 's personal flag ; it was also used by Governors , Lieutenant Governors , Chief
Commissioners and other British officers in India .
</item 3>

<item 4>
Governor-General of India
The officer had direct control only over Fort William , but supervised other British East India Company officials in India . Complete authority over all of
British India was granted in 1833 , and the official came to be known as the `` Governor - General of India '' . In 1858 , the territories of the East India
Company came under the direct control of the British government ; see British Raj . The governor - general ( now also the viceroy ) headed the central
government of India , which administered the provinces of British India , including the Punjab , Bengal , Bombay , Madras , the United Provinces , and others .
However , much of India was not ruled directly by the British government ; outside the provinces of British India , there were hundreds of nominally sovereign
princely states or `` native states '' , whose relationship was not with the British government , but directly with the monarch . To reflect the governor -
general 's role as the representative of the monarch to the feudal rulers of the princely states , from 1858 the term Viceroy and Governor - General of India (
known in short as the Viceroy of India ) was applied to him .
</item 4>

<item 5>
Governor-General of India
.. Governors - General of India ( 1833 -- 1858 ) Bentinck Metcalfe Auckland Ellenborough Bird Hardinge Dalhousie Canning Governors - General and Viceroys of
India ( 1858 -- 1947 ) Canning Elgin Napier Denison Lawrence Mayo Strachey Napier Northbrook Lytton Ripon Dufferin Lansdowne Elgin Curzon Minto Penshurst
Chelmsford Reading Irwin Willingdon Wavell Mountbatten Governors - General of the Union of India ( 1947 -- 1950 ) Mountbatten Rajagopalachari Representatives of
the monarch in Commonwealth realms and Dominions National Counsellors of State United Kingdom Governors - general Antigua and Barbuda Australia Bahamas Barbados
Belize Canada Grenada Jamaica New Zealand Papua New Guinea Saint Kitts and Nevis Saint Lucia Saint Vincent and the Grenadines Solomon Islands Tuvalu
Sub-national Australia Governors New South Wales Queensland South Australia Tasmania Victoria Western Australia Administrator Northern Territory Canada
Lieutenant governors Alberta British Columbia Manitoba New Brunswick Newfoundland Nova Scotia Ontario Prince Edward Island Quebec Saskatchewan Realm of New
Zealand Governor - general Niue ,
</item 5>

<item 6>
Governor-General of India
The power to elect the Governor - General was retained by the Court of Directors , but the choice became subject to the Sovereign 's approval . After the Indian
Rebellion of 1857 , the East India Company 's territories in India were put under the direct control of the Sovereign . The Government of India Act 1858 vested
the power to appoint the Governor - General in the Sovereign . The Governor - General , in turn , had the power to appoint all lieutenant governors in India ,
subject to the Sovereign 's approval . India and Pakistan acquired independence in 1947 , but Governors - General continued to be appointed over each nation
until republican constitutions were written . Louis Mountbatten , 1st Earl Mountbatten of Burma remained Governor - General of India for some time after
independence , but the two nations were otherwise headed by native Governors - General . India became a secular republic in 1950 ; Pakistan became an Islamic
one in 1956 . Functions ( edit ) Lord Curzon in his robes as Viceroy of India , a post he held from 1899 to 1905 .
</item 6>

<item 7>
The Governor-General’s office began under the East India Company, with Warren Hastings its first holder in 1774. Its authority expanded from Bengal to all
British India in 1833. After Company rule ended in 1858, the officeholder also represented the monarch and was commonly called the Viceroy. Following
independence in 1947, India and Pakistan retained separate, largely ceremonial governors-general until becoming republics. Louis Mountbatten was independent
India’s first; C. Rajagopalach
</item 7>

<item 8>
Governor-General of India
He was referred to as ' His Excellency ' and addressed as ' Your Excellency ' . From 1858 to 1947 , the Governor - General was known as the Viceroy of India (
from the French roi , meaning ' king ' ) , and wives of Viceroys were known as Vicereines ( from the French reine , meaning ' queen ' ) . The Vicereine was
referred to as ' Her Excellency ' and was also addressed as ' Your Excellency ' . Neither title was employed while the Sovereign was in India . However , the
only reigning British Sovereign to visit India during the period of British rule was King George V , who accompanied by his consort Queen Mary attended the
Delhi Durbar in 1911 . When the Order of the Star of India was founded in 1861 , the Viceroy was made its Grand Master ex officio . The Viceroy was also made
the ex officio Grand Master of the Order of the Indian Empire upon its foundation in 1877 . Most Governors - General and Viceroys were peers .
</item 8>

<item 9>
Governor-General of India
The Charter Act 1833 made further changes to the structure of the Council . The Act was the first law to distinguish between the executive and legislative
responsibilities of the Governor - General . As provided under the Act , there were to be four members of the Council elected by the Court of Directors . The
first three members were permitted to participate on all occasions , but the fourth member was only allowed to sit and vote when legislation was being debated .
In 1858 , the Court of Directors ceased to have the power to elect members of the Council . Instead , the one member who had a vote only on legislative
questions came to be appointed by the Sovereign , and the other three members by the Secretary of State for India . The Indian Councils Act 1861 made several
changes to the Council 's composition . Three members were to be appointed by the Secretary of State for India , and two by the Sovereign . ( The power to
appoint all five members passed to the Crown in 1869 ) . The Viceroy was empowered to appoint an additional six to twelve members ( changed to ten to sixteen in
1892 , and to sixty in 1909 ) .
</item 9>

<item 10>
Governor-General of India
The first Governor - General of British India was Warren Hastings , and the first Governor - General of independent India was Louis Mountbatten . Contents (
hide ) 1 History 2 Functions 3 Council 4 Style and title 5 Flag 6 Residence 7 Insignia 8 See also 9 References 10 Further reading History ( edit ) Warren
Hastings , the first Governor - General of Fort William from 1773 to 1785 . Many parts of the Indian subcontinent were governed by the East India Company ,
which nominally acted as the agent of the Mughal Emperor . In 1773 , motivated by corruption in the Company , the British government assumed partial control
over the governance of India with the passage of the Regulating Act of 1773 . A Governor - General and Supreme Council of Bengal were appointed to rule over the
Presidency of Fort William in Bengal . The first Governor - General and Council were named in the Act . The Charter Act 1833 replaced the Governor - General and
Council of Fort William with the Governor - General and Council of India .
</item 10>

<item 11>
Governor-General of India
Pp. 298 , ISBN 978 - 0 - 14 - 013836 - 8 . Governors - General of India Governors of the Presidency of Fort William ( 1774 -- 1833 ) Hastings Macpherson
Cornwallis Shore Clarke Mornington Cornwallis Barlow Minto Moira Adam Amherst Bayley Bentinck ...
</item 11>

<item 12>
Governor-General of India
, CIE , ( editor ) ( 1910 ) Selections from the State Papers of the Governors - General of India ; Warren Hastings ( 2 vols ) , Oxford : Blackwell 's
Encyclopædia Britannica ( `` British Empire '' and `` Viceroy '' ) , London : Cambridge University Press , 1911 , 11th edition , James , Lawrence ( 1997 ) Raj :
the Making and Unmaking of British India London : Little , Brown & Company ISBN 0 - 316 - 64072 - 7 Keith , A.B. ( editor ) ( 1922 ) Speeches and Documents on
Indian Policy , 1750 -- 1921 , London : Oxford University Press Oldenburg , P. ( 2004 ) . `` India . '' Microsoft Encarta Online Encyclopedia . ( Archived 2009
- 10 - 31 ) mountbattenofburma.com -- Tribute & Memorial website to Louis , 1st Earl Mountbatten of Burma Further Reading ( edit ) Wikimedia Commons has media
related to Governors - General of India . Arnold , Sir Edwin ( 1865 ) .
</item 12>

<item 13>
Governor-General of India
Lord Mountbatten addressing the Chamber of Princes as Crown Representative in the 1940s The Governor - General originally had power only over the Presidency of
Fort William in Bengal . The Regulating Act , however , granted them additional powers relating to foreign affairs and defence . The other Presidencies of the
East India Company ( Madras , Bombay and Bencoolen ) were not allowed to declare war on or make peace with an Indian prince without receiving the prior approval
of the Governor - General and Council of Fort William . The powers of the Governor - General , in respect of foreign affairs , were increased by the India Act
1784 . The Act provided that the other Governors under the East India Company could not declare war , make peace or conclude a treaty with an Indian prince
unless expressly directed to do so by the Governor - General or by the Company 's Court of Directors . While the Governor - General thus became the controller
of foreign policy in India , he was not the explicit head of British India . That status came only with the Charter Act 1833 , which granted him ``
superintendence , direction and control of the whole civil and military Government '' of all of British India .
</item 13>

<item 14>
Governor-General of India
The Government of India Act 1833 converted the title into `` Governor - General of India . '' The title `` Viceroy and Governor - General '' was first used in
the queen 's proclamation appointing Viscount Canning in 1858 . It was never conferred by an act of parliament , but was used in warrants of precedence and in
the statutes of knightly orders . In usage , `` viceroy '' is employed where the governor - general 's position as the monarch 's representative is in view .
The viceregal title was not used when the sovereign was present in India . It was meant to indicate new responsibilities , especially ritualistic ones , but it
conferred no new statutory authority . The governor - general regularly used the title in communications with the Imperial Legislative Council , but all
legislation was made only in the name of the Governor - General - in - Council ( or the Government of India ) . The Governor - General was styled Excellency and
enjoyed precedence over all other government officials in India . He was referred to as ' His Excellency ' and addressed as ' Your Excellency ' .
</item 14>

<item 15>
Governor-General of India
The five individuals appointed by the Sovereign or the Indian Secretary headed the executive departments , while those appointed by the Viceroy debated and
voted on legislation . In 1919 , an Indian legislature , consisting of a Council of State and a Legislative Assembly , took over the legislative functions of
the Viceroy 's Council . The Viceroy nonetheless retained significant power over legislation . He could authorise the expenditure of money without the
Legislature 's consent for `` ecclesiastical , political ( and ) defense '' purposes , and for any purpose during `` emergencies . '' He was permitted to veto ,
or even stop debate on , any bill . If he recommended the passage of a bill , but only one chamber cooperated , he could declare the bill passed over the
objections of the other chamber . The Legislature had no authority over foreign affairs and defence . The President of the Council of State was appointed by the
Viceroy ; the Legislative Assembly elected its President , but the election required the Viceroy 's approval . Style and title ( edit ) Until 1833 , the title
of the position was `` Governor - General of Bengal '' .
</item 15>

<item 16>
Governor-General of India
The Act also granted legislative powers to the Governor - General and Council . After 1858 , the Governor - General ( now usually known as the Viceroy )
functioned as the chief administrator of India and as the Sovereign 's representative . India was divided into numerous provinces , each under the head of a
Governor , Lieutenant Governor or Chief Commissioner or Administrator . Governors were appointed by the British Government , to whom they were directly
responsible ; Lieutenant Governors , Chief Commissioners , and Administrators , however , were appointed by and were subordinate to the Viceroy . The Viceroy
also oversaw the most powerful princely rulers : the Nizam of Hyderabad , the Maharaja of Mysore , the Maharaja ( Scindia ) of Gwalior , the Maharaja of Jammu
and Kashmir and the Gaekwad ( Gaekwar ) Maharaja of Baroda . The remaining princely rulers were overseen either by the Rajputana Agency and Central India Agency
, which were headed by representatives of the Viceroy , or by provincial authorities .
</item 16>

<item 17>
Governor-General of India
Hindustan Times . 20 July 2011 . Archived from the original on 17 July 2012 . Jump up ^ Queen Victoria 's Proclamation Jump up ^ H. Verney Lovett , `` The
Indian Governments , 1858 -- 1918 '' , The Cambridge History of the British Empire , Volume V : The Indian Empire , 1858 -- 1918 ( Cambridge University Press ,
1932 ) , p. 226 . Jump up ^ Arnold P. Kaminsky , The India Office , 1880 -- 1910 ( Greenwood Press , 1986 ) , p. 126 . Association of Commonwealth Archivists
and Record Managers ( 1999 ) `` Government Buildings -- India '' Forrest , G.W.
</item 17>

<item 18>
Governor-General of India
When at sea , only the Viceroy flew the flag from the mainmast , while other officials flew it from the foremast . From 1947 to 1950 , the Governor - General of
India used a dark blue flag bearing the royal crest ( a lion standing on the Crown ) , beneath which was the word ' India ' in gold majuscules . The same design
is still used by many other Commonwealth Realm Governors - General . This last flag was the personal flag of the Governor - General only . Residence ( edit )
Government House served as the Governor - General 's residence during most of the nineteenth century . The Governor - General of Fort William resided in
Belvedere House , Calcutta , until the early nineteenth century , when Government House was constructed . In 1854 , the Lieutenant Governor of Bengal took up
residence there . Now , the Belvedere Estate houses the National Library of India . Lord Wellesley , who is reputed to have said that ' India should be governed
from a palace , not from a country house ' , constructed a grand mansion , known as Government House , between 1799 and 1803 .
</item 18>

<item 19>
Governor-General of India
Governor - General of India - Wikipedia Governor - General of India Jump to : navigation , search This article is about the position of Governor - General of
India . For individual Governor - Generals , see List of governors - general of India . Viceroy and Governor - General of India Standard of the Governor -
General Louis Mountbatten , the last Viceroy of India & the first Governor - General during the dominion period Style His Excellency Residence Viceroy 's House
Appointer East India Company ( to 1858 ) Monarch of India ( from 1858 ) Formation 20 October 1774 First holder Warren Hastings Final holder Chakravarthi
Rajagopalachari Abolished 26 January 1950 The Governor - General of India ( or , from 1858 to 1947 , officially the Viceroy and Governor - General of India ,
commonly shortened to Viceroy of India ) was originally the head of the British administration in India and , later , after Indian independence in 1947 , the
representative of the Indian head of state . The office was created in 1773 , with the title of Governor - General of the Presidency of Fort William .
</item 19>

<item 20>
Governor-General of India
The title of viceroy was abandoned when British India split into the two independent dominions of India and Pakistan , but the office of governor - general
continued to exist in each country separately -- until they adopted republican constitutions in 1950 and 1956 , respectively . Until 1858 , the governor -
general was selected by the Court of Directors of the East India Company , to whom he was responsible . Thereafter , he was appointed by the sovereign on the
advice of the British government ; the Secretary of State for India , a member of the UK Cabinet , was responsible for instructing him on the exercise of his
powers . After 1947 , the sovereign continued to appoint the governor - general , but did so on the advice of the Indian government . Governors - General served
at the pleasure of the sovereign , though the practice was to have them serve five - year terms . Governors - General could have their commission rescinded ;
and if one was removed , or left , a provisional governor - general was sometimes appointed until a new holder of the office could be chosen .
</item 20>
=== END ITEM id=fafabc0551267897 ===
