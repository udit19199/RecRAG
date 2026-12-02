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

=== ITEM id=3829a9ba74f6bdc7 ===
Gold sentences and facts:
Sentence 0: `` Bad Boys '' is a 1987 song by the Jamaican reggae band Inner Circle , which obtained high popularity in the United States after its re-release in 1993 , peaking at number 8 on the Billboard Hot 100 and number 7 on the Top 40 Mainstream . It is well known as the opening theme to the U.S. TV show Cops .
  Fact 0.0: Bad Boys is a 1987 song.
  Fact 0.1: Bad Boys is a song by the Jamaican reggae band Inner Circle.
  Fact 0.2: Bad Boys obtained high popularity in the United States after its re-release in 1993.
  Fact 0.3: Bad Boys peaked at number 8 on the Billboard Hot 100.
  Fact 0.4: Bad Boys peaked at number 7 on the Top 40 Mainstream.
  Fact 0.5: Bad Boys is well known as the opening theme to the U.S. TV show Cops.

Retrieved items:
<item 1>
Blue Bloods (season 5)
Frank tells the married Senator that the arresting officer proclaimed `` off the record '' that the two were having a lovers ' quarrel in the car . McCreary
pleads for a way to bury the arrest and save his reputation , but Frank is more worried about giving the arresting officer the impression that the P.C. can be
bought . 110 21 `` New Rules '' John Behring Ian Biederman April 24 , 2015 ( 2015 - 04 - 24 ) 521 9.99 Shortly after Frank awards Deputy Chief Donald Kent (
Dennis Haysbert ) , commander of the NYPD gang division , with his second star , Kent and his wife Margret are shot and killed in a likely gang hit . Frank
personally assigns Danny to the case , but impresses upon his son that everything must be done by the book . Danny believes he can get information from Hector ,
who witnessed the hit and is in the hospital with a stray bullet wound , but Hector fears the gangs and does n't want to cause any trouble .
</item 1>

<item 2>
Law & Order: Special Victims Unit
Jump up ^ Otterson , Joe ( May 25 , 2017 ) . `` ' Law and Order : SVU ' Taps ' Chicago Justice ' EP Michael Chernuchin as New Showrunner '' . Deadline.com .
Retrieved May 27 , 2017 . Jump up ^ Green and Dawn ( 2009 ) , pp. 2 -- 3 ^ Jump up to : Kimpton , Roger . `` Hollywood on the Palisades '' ; Palisade magazine ;
Summer 2010 ; Pages 12 -- 15 Jump up ^ Green and Dawn ( 2009 ) , p. 14 Jump up ^ Wright , E. Assata . `` Getting the film crews back to NJ '' , The Union City
Reporter , February 13 , 2011 , pages 5 and 7 Jump up ^ Ausiello , Michael ( May 14 , 2010 ) . `` It 's official : NBC cancels ' Law & Order ' '' . Jump up ^
Andreeva , Nellie ( June 25 , 2010 ) .
</item 2>

<item 3>
Blue Bloods (season 5)
Appearing regularly and receiving `` special guest star '' billing are Gregory Jbara as Deputy Commissioner of Public Information Garrett Moore , Robert
Clohessy as Lt. Sidney Gormley , and Abigail Hawk as Detective Baker , Frank 's primary aide . Main Cast ( edit ) Tom Selleck as Police Commissioner Francis ``
Frank '' Reagan Donnie Wahlberg as Detective Daniel `` Danny '' Reagan Bridget Moynahan as ADA Erin Reagan - Boyle Will Estes as Officer Jamison `` Jamie ''
Reagan Len Cariou as Henry Reagan Amy Carlson as Linda Reagan Sami Gayle as Nicole `` Nicky '' Reagan - Boyle Recurring Cast ( edit ) Marisa Ramirez as
Detective Maria Baez Vanessa Ray as Officer Edit `` Eddie '' Janko Abigail Hawk as Detective Abigail Baker Gregory Jbara as Deputy Commissioner of Public
Information Garrett Moore Robert Clohessy as Lieutenant Sidney Gormley Broadcast ( edit ) The season airs simultaneously on CTV in Canada . In Africa , it began
airing on Dstv on October 23 , 2014 . In the United Kingdom and Ireland , it began on Sky Atlantic on November 5 , 2014 .
</item 3>

<item 4>
Like a Boss
Banks , however , claims that he has yet to see any sort of a royalty for the song . Another track from the duo was later featured on the band 's 2011 album
Turtleneck & Chain in the song `` Shy Ronnie 2 : Ronnie & Clyde . '' Censorship ( edit ) This section does not cite any sources . Please help improve this
section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2015 ) ( Learn how and when to remove this
template message ) On the NBC version of this digital short , the part where Andy has a gun in his mouth and whines , `` Oh fuck , man , I ca n't fuckin ' do it
. Shit ! '' had the shot of Andy with the gun in his mouth shortened and redubbed the line to , `` Oh crap , man , I ca n't effin ' do it . Ugh ! ! ''
References ( edit ) Jump up ^ Van Dril , Eric ( 5 April 2009 ) . `` ' SNL ' Digital Short : ' Like A Boss ' ( With Video ) '' .
</item 4>

<item 5>
The Partridge Family
More than one song was used as the theme song . Season 1 episodes feature the song `` When We 're Singin ' '' , which was replaced in subsequent seasons with ``
C'mon Get Happy '' . `` Five of us , and Mom working all day , we knew we could help her if our music would pay , Danny got Reuben to sell our song , and it
really came together when Mom sang along ... '' ( from `` When We 're Singin ' '' ) Later , under Farrell 's direction , the new version had new lyrics sung to
the `` When We 're Singin ' '' tune . With the new chorus finalized , `` C'mon Get Happy '' showcased the new verse : `` We had a dream , we 'd go travelin '
together , We 'd spread a little lovin ' then we 'd keep movin ' on .
</item 5>

<item 6>
Law & Order: Special Victims Unit
Law & Order : Special Victims Unit - Wikipedia Law & Order : Special Victims Unit Jump to : navigation , search For the current season , see Law & Order :
Special Victims Unit ( season 19 ) . Law & Order : Special Victims Unit Also known as Law & Order : SVU SVU Genre Police procedural Legal drama Thriller Created
by Dick Wolf Starring Christopher Meloni Mariska Hargitay Richard Belzer Dann Florek Michelle Hurd Stephanie March Ice - T B.D. Wong Diane Neal Tamara Tunie
Adam Beach Michaela McManus Danny Pino Kelli Giddish Raúl Esparza Peter Scanavino Opening theme Theme of Law & Order : Special Victims Unit Composer ( s ) Mike
Post Country of origin United States Original language ( s ) English No. of seasons 19 No. of episodes 421 ( list of episodes ) Production Executive producer (
s ) Dick Wolf Robert Palm ( season 1 ) David J.
</item 6>

<item 7>
Blue Bloods (season 5)
Danny hears a waitress who sounds like one of the robbers . He later visits the woman 's husband and find he has no legs and is also suffering from traumatic
brain injury the result of combat . He tells the detectives he has had numerous delays in approval for treatment from the Veteran 's Administration , but that
his wife was able to come up with $100,000 in a `` fundraiser '' . Danny and Maria realize the bank robbery was the `` fundraiser '' , but they do not let on
the soldier . Danny also finds out the woman was cheating on her husband , he gets photographic proof and he uses it as leverage to get her to confess . Each
member of the group ultimately receives five years in prison , while Danny and Frank are able to pull some strings with the VA to get the soldier treated
immediately . Meanwhile , the work of a guerilla street artist named Spanky ( in the vein of Banksy ) is causing public scares in the form of pop - ups that
emerge from unattended bags . This creates a rift between Garrett and Gormley on how to treat these actions while maintaining the image of the NYPD .
</item 7>

<item 8>
Jack McCoy
It 's You '' Season 7 Episode 15 : `` Sideshow '' Law & Order : Special Victims Unit Season 1 Episode 15 : `` Entitled '' Season 9 Episode 7 : `` Blinded ''
Season 11 Episode 21 : `` Torch '' Season 19 Episode 13 : `` The Undiscovered Country '' Law & Order : Trial by Jury Episode 1 : `` The Abominable Showman ''
Episode 8 : `` Skeleton '' References ( edit ) Jump up ^ ( 1 ) . New York Landmarks Conservancy . ^ Jump up to : `` Trophy '' . Law & Order . Season 6 . Episode
12 . January 31 , 1996 . NBC . Jump up ^ `` Chosen '' . Law & Order . Season 13 . Episode 11 . January 15 , 2003 . NBC . Jump up ^ `` The Drowned and the Saved
'' . Law & Order . Season 19 . Episode 22 . June 3 , 2009 . NBC . ^ Jump up to : `` Aftershock '' . Law & Order . Season 6 .
</item 8>

<item 9>
Jack McCoy
( hide ) Law & Order Characters Police Sgt . Max Greevey Sgt . Phil Cerreta Lennie Briscoe Joe Fontana Ed Green Cyrus Lupo Mike Logan Rey Curtis Nick Falco Nina
Cassady Kevin Bernard Captain Donald Cragen Lieutenant Anita Van Buren District attorneys Benjamin Stone Jack McCoy Michael Cutter Paul Robinette Claire Kincaid
Jamie Ross Abbie Carmichael Serena Southerlyn Alexandra Borgia Connie Rubirosa Adam Schiff Nora Lewin Arthur Branch Recurring characters Elizabeth Olivet , Ph.
D . Emil Skoda , M.D. Elizabeth Rodgers , M.D.
</item 9>

<item 10>
Bad Boys (Inner Circle song)
Chart performance ( edit ) Weekly charts ( edit ) Year Chart Peak position 1991 Finland ( Suomen virallinen lista ) Norway ( VG - lista ) Sweden (
Sverigetopplistan ) Australia ( ARIA ) 25 Austria ( Ö3 Austria Top 40 ) 21 Canada Top Singles ( RPM ) 19 Germany ( Official German Charts ) 35 Ireland ( IRMA )
26 New Zealand ( Recorded Music NZ ) 5 UK Singles ( Official Charts Company ) 52 US Billboard Hot 100 8 US Billboard Hot Dance Music / Maxi - Singles Sales 15
US Billboard Hot R&B Singles 58 US Billboard Rhythmic Top 40 27 US Billboard Top 40 Mainstream 7 2006 US Billboard Hot Ringtones 10 2007 US Billboard Hot
Ringtones 20 Year - end charts ( edit ) Chart ( 1993 ) Rank New Zealand ( Recorded Music NZ ) 15 US Billboard Hot 100 69 In popular culture ( edit ) `` Bad Boys
'' was selected as the theme song to Cops because a field producer for the show happened to be a fan of Inner Circle .
</item 10>

<item 11>
Law & Order: Special Victims Unit
The last round had been narrowed down to seven finalists . For the female lead , Detective Olivia Benson , actresses Samantha Mathis , Reiko Aylesworth , and
Mariska Hargitay were being considered . For the male role , Detective Elliot Stabler , the finalists were Tim Matheson , John Slattery , Nick Chinlund , and
Christopher Meloni . Hargitay and Meloni had auditioned in the final round together and , after the actors left , there was a moment of dead silence , after
which Wolf blurted out , `` Oh well . There 's no doubt who we should choose -- Hargitay and Meloni . '' Wolf believed the duo had the perfect chemistry
together from the first time he saw them together , and they ended up being his first choice . Garth Ancier , then head of NBC Entertainment , agreed , and the
rest of the panel assembled began voicing their assent . The first actor to be cast for the show was Dann Florek .
</item 11>

<item 12>
Jack McCoy
Episode 8 . November 29 , 1995 . NBC . Jump up ^ `` Thrill '' . Law & Order . Season 8 . Episode 1 . September 24 , 1997 . NBC . Jump up ^ `` Under God '' . Law
& Order . Season 13 . Episode 12 . February 5 , 2003 . NBC . Jump up ^ `` Listing for `` Confidential '' `` . The Futon Critic ( Press release ) . NBC Universal
. February 19 , 2010 . ^ Jump up to : Tucker , Ken . `` TV : Sam Waterston 's bark keeps giving Law & Order its bite '' , Entertainment Weekly 1026 ( December
19 , 2008 ) : 49 . ( hide ) Law & Order Characters Police Sgt . Max Greevey Sgt .
</item 12>

<item 13>
Bad Boys (Inner Circle song)
It is well known as the opening theme to the U.S. TV show Cops . Contents ( hide ) 1 History 2 Chart performance 2.1 Weekly charts 2.2 Year - end charts 3 In
popular culture 4 See also 5 References 6 External links History ( edit ) The song was originally released in 1987 on the album One Way and obtained minor
airplay and poor sales . However , in 1992 , it was also included on the Bad to the Bone album , and the song was released as a single in 1993 , after the
unexpected success of their previous international hit single `` Sweat ( A La La La La Long ) '' . `` Bad Boys '' reached number 52 in the United Kingdom and
number 8 in the United States ; in the latter territory , it was certified Gold and sold 600,000 copies . The song was also released as B - side on Inner Circle
's 1992 single `` Sweat ( A La La La La Long ) '' . The song was also released as a single in mid-1991 in Norway ; it peaked at number one for three weeks .
</item 13>

<item 14>
Stranger Things
The show 's theme is based on an unused work Stein composed much earlier that ended up in the library of work they shared with the production staff , who
thought that with some reworking would be good for the opening credits . In addition to original music , Stranger Things features period music from artists
including The Clash , Joy Division , Toto , New Order , The Bangles , Foreigner , Echo and the Bunnymen , Peter Gabriel , and Corey Hart , as well as excerpts
from Tangerine Dream , John Carpenter , and Vangelis . In particular , The Clash 's `` Should I Stay or Should I Go '' was specifically picked to play at
pivotal moments of the story , such as when Will is trying to communicate with Joyce from the Upside Down . Soundtracks Stranger Things ' original soundtrack ,
consisting of 75 songs from Stein and Dixon split across two volumes , was released by Lakeshore Records . Digital release and streaming options were released
on August 10 and 19 , 2016 for the two volumes , respectively , while retail versions were available on September 16 and 23 , 2016 .
</item 14>

<item 15>
California Highway Patrol
Peyer declined to provide a sample , nor explain why he declined to do so . Media references ( edit ) CHiPs was a fictional television drama show ( 1977 - 1983
) about the CHP , and the CHP helped out in the 1955 TV show Highway Patrol starring Broderick Crawford . Also the CHiPs TV series was made into a modern
television film called CHiPs ' 99 . A comical motion picture version of the show has been released in 2017 ( CHiPS ) but it has not been endorsed by the CHP at
all . Former CHP Commissioner Maury Hannigan was the host of the syndicated TV series Real Stories of the Highway Patrol , which aired in the mid-to - late
1990s . The show featured not just the CHP , but also the Minnesota State Patrol , the Nevada Highway Patrol , the Alaska State Troopers , the South Dakota
Highway Patrol , the Rhode Island State Police , the Massachusetts State Police , the West Virginia State Police and many other state police and highway patrol
agencies in the United State of America , and in one episode , the Royal Newfoundland Constabulary .
</item 15>

<item 16>
Jack McCoy
Law & Order . Season 6 . Episode 23 . May 22 , 1996 . NBC . ^ Jump up to : `` In Vino Veritas '' . Law & Order . Season 17 . Episode 17 . November 3 , 2006 .
NBC . Jump up ^ `` Wannabe '' . Law & Order . Season 5 . Episode 16 . March 15 , 1995 . NBC . Jump up ^ `` Patient Zero '' . Law & Order . Season 14 . Episode 3
. October 8 , 2003 . NBC . Jump up ^ `` Fame '' . Law & Order . Season 17 . Episode 1 . September 22 , 2006 . NBC . Jump up ^ `` Excalibur '' . Law & Order .
Season 18 . Episode 18 . May 21 , 2008 . NBC . Jump up ^ `` Loco Parentis '' . Law & Order . Season 10 . Episode 10 . January 5 , 2000 . NBC .
</item 16>

<item 17>
Law & Order: Special Victims Unit
Cast and characters ( edit ) Main article : List of Law & Order : Special Victims Unit characters Cast Character Rank / Position Seasons Notes Regular Recurring
Guest Christopher Meloni Elliot Stabler Detective 1 -- 12 Mariska Hargitay Olivia Benson Lieutenant 1 -- Richard Belzer John Munch DA Investigator 1 -- 15 15 ,
17 Dann Florek Donald Cragen Captain 1 -- 15 16 Michelle Hurd Monique Jeffries Detective 1 -- 2 Stephanie March Alexandra Cabot Assistant District Attorney 2 --
5 , 11 2 , 10 , 13 6 Ice - T Odafin `` Fin '' Tutuola Detective 2 -- Tamara Tunie Melinda Warner Medical Examiner 7 -- 12 2 -- 6 , 13 -- 17 19 B.D.
</item 17>

<item 18>
Law & Order: Special Victims Unit
Of the latter change , Warren Leight said , `` those scenes ( which featured Fuente ) can be dry '' and hired Gilbert Gottfried as a more comedic replacement .
In addition to these changes , Linus Roache became a recurring cast member in his role of Michael Cutter , whom he played on Law & Order ; on SVU former
Executive ADA Cutter serves as the Bureau Chief for ADAs attached to the Special Victims Unit . In season 14 , Raúl Esparza joined the cast in a recurring
capacity as ADA Rafael Barba and prior to the season 15 premiere , Esparza was promoted to a series regular . Also in season 15 , Belzer departed the cast in
the fifth episode , `` Wonderland Story '' , in which Sgt . Munch retired from the NYPD and took a job in the DA 's office as an investigator . Later in the
season , Captain Cragen announced his departure from the NYPD , which made newly promoted Sgt . Benson the temporary squad commander . In leaving the cast ,
Florek ended a 400 - episode run as Captain Cragen .
</item 18>

<item 19>
Law & Order: Special Victims Unit
Commanding officers Donald Cragen Olivia Benson Assistant District Attorneys Alexandra Cabot Casey Novak Kim Greylek Rafael Barba Doctors George Huang Melinda
Warner Other characters Barry Moredock Brian Cassidy Elizabeth Donnelly Michael Cutter Sonya Paxton Jack McCoy Seasons Episodes Season 1 5 6 7 8 9 10 11 12 13
14 15 16 17 18 19 Notable episodes `` Payback '' `` 911 '' `` Authority '' `` Cold '' `` Zebras '' `` Behave '' `` Smoked '' `` Scorched Earth '' `` Justice
Denied '' `` Father Dearest '' `` Rhodium Nights '' `` Lost Reputation '' `` Above Suspicion '' `` Acceptable Loss '' `` Manhattan Vigil '' `` Comic Perversion
'' `` Glasgowman 's Wrath '' `` Chicago Crossover '' See also Cast members Awards and nominations Law & Order franchise Chicago franchise Chicago Fire
Characters Matthew Casey Kelly Severide Episodes Season 1 5 6 Chicago P.D.
</item 19>

<item 20>
NBC Sunday Night Football
Singer Pink sang the theme song for the broadcast in 2006 , a reworking of the Joan Jett song `` I Hate Myself for Loving You '' retitled `` Waiting All Day for
Sunday Night '' . Several alternative versions were used throughout the season , substituting different lyrics when appropriate ( such as `` Waiting All Year
For Opening Night '' ) . In 2007 , country singer Faith Hill replaced Pink as the singer of the opening theme , and a new arrangement of the Joan Jett song
coincided with her debut . The Faith Hill intro , in particular , was not without criticism and parody . The intro was lampooned in the October 9 , 2010 episode
of Saturday Night Live , with host Jane Lynch as Hill ( with Jason Sudeikis as Al Michaels and Bill Hader as Cris Collinsworth ) . In the 30 Rock episode ``
Season 4 '' , the character of Jenna Maroney ( Jane Krakowski ) sings what appears to be an allusion to the Faith Hill intro for NBC 's fictional Tennis Night
in America program .
</item 20>
=== END ITEM id=3829a9ba74f6bdc7 ===

=== ITEM id=84f2bb9c9a578841 ===
Gold sentences and facts:
Sentence 0: Although Surface Pro 4 is backward compatible with Type Cover accessory of Surface Pro 3 , an attachable keyboard which doubles as a screen protector , the Surface Pro 4 Type Cover has been announced with and without a fingerprint ID sensor . The new Type Cover is thinner and lighter than its predecessor , has improved magnetic stability for lap use , a mechanical keyboard with improved key spacing , as well as a larger touchpad .
  Fact 0.0: Surface Pro 4 is backward compatible with the Type Cover accessory of Surface Pro 3.
  Fact 0.1: The Type Cover is an attachable keyboard that doubles as a screen protector.
  Fact 0.2: The Surface Pro 4 Type Cover has been announced with a fingerprint ID sensor.
  Fact 0.3: The Surface Pro 4 Type Cover has been announced without a fingerprint ID sensor.
  Fact 0.4: The new Type Cover is thinner than its predecessor.
  Fact 0.5: The new Type Cover is lighter than its predecessor.
  Fact 0.6: The new Type Cover has improved magnetic stability for lap use.
  Fact 0.7: The new Type Cover has a mechanical keyboard with improved key spacing.
  Fact 0.8: The new Type Cover has a larger touchpad.

Retrieved items:
<item 1>
Surface Pro 4
Jump up ^ Coppock , Mark ( 16 December 2015 ) . `` You can now customize the Surface Pen buttons on your Surface Book and Surface Pro '' . WinBeta . Jump up ^
Microsoft has no response to Surface Pro 4 screen flickers Computerworld Jump up ^ `` Surface Pro 4 owners are putting their tablets in freezers to fix screen
flickering issues # flickergate '' . The Verge . Retrieved 2018 - 02 - 02 . Jump up ^ `` We are 1800 + customers who lost $2.8 + Millions due to faulty /
defective Microsoft Surface Pro 4 devices '' . Flicker Gate . Retrieved 2018 - 02 - 02 . Jump up ^ `` $14 bn tax hit , Surface Pro screens keep dying -- but it
's not all good news at Microsoft '' . Retrieved 2018 - 02 - 02 . Jump up ^ Microsoft promises fixes for several long - standing Surface problems Computerworld
Jump up ^ Devindra , Hardawar ( 21 November 2015 ) .
</item 1>

<item 2>
Surface Pro 4
Surface Pro 4 - wikipedia Surface Pro 4 Jump to : navigation , search Surface Pro 4 Developer Microsoft Product family Surface Type 2 - in - 1 detachable
Generation 4th Release date October 26 , 2015 Introductory price $899 ( £ 749 ) Operating system Windows 10 Pro CPU Intel Skylake low - voltage dual - core : m3
- 6Y30 900 MHz up to 2.2 GHz , 4 MB cache , 4.5 W i5 - 6300U 2.4 up to 3.0 GHz , 3 MB cache , 15 W i7 - 6650U 2.2 up to 3.4 GHz , 4 MB cache , 15 W Memory 4 GB
, 8 GB , or 16 GB Storage PCI - Express SSD : 128 GB , 256 GB , 512 GB , or 1 TB Display 12.
</item 2>

<item 3>
Surface Pro 4
( 1994 ) Champagne ( 2002 ) Mojave Experiment ( 2006 ) I 'm a PC ( 2008 ) Scroogled ( 2012 ) Criticism Bundling of Microsoft Windows Clippy iLoo Internet
Explorer Microsoft Bob _NSAKEY Windows XP Vista 10 Litigation Alcatel - Lucent v. Microsoft Apple v. Microsoft European Union Microsoft competition case
Microsoft v. Lindows Microsoft vs. MikeRoweSoft Microsoft v. Shah United States v. Microsoft ( 2001 antitrust case ) Microsoft Ireland case Acquisitions
6Wunderkinder Altamira Software AltspaceVR aQuantive Azyxxi The Blue Ribbon SoundWorks Beam Bungie Calista Technologies Colloquis Connectix Consumers Software
Danger Farecast FASA Studio Fast Search & Transfer Firefly Forethought GIANT Company Software GreenButton Groove Networks High Heat Major League Baseball
Hotmail Jellyfish.
</item 3>

<item 4>
Surface Pro 4
TechRadar.com . Retrieved 17 November 2015 . Preceded by Surface Pro 3 Surface Pro 4 4th generation Succeeded by Surface Pro ( 2017 ) Windows - powered tablet
computers and 2 - in - 1 PCs Windows 10 available Acer Iconia Tab W500 Iconia Tab W510 Iconia W700 Asus Transformer VivoTab Dell XPS 12 HP Envy X2 Lenovo
IdeaPad Yoga 11S Yoga 13 Lynx ThinkPad ThinkPad Helix ThinkPad Tablet 2 ThinkPad 8 ThinkPad 10 ThinkPad Yoga Microsoft Surface Pro Surface Pro 2 Surface Pro 3
Surface 3 Surface Pro 4 Surface Book Surface Pro ( 5th generation ) Surface Book 2 Samsung Ativ Ativ Q Galaxy TabPro S Galaxy Book Huawei MateBook Windows RT
Asus VivoTab RT Dell XPS 10 Lenovo IdeaPad Yoga 11 Nokia Lumia 2520 Surface Surface 2 Samsung Ativ Tab Microsoft History Outline People Founders Bill Gates Paul
Allen Board of directors John W.
</item 4>

<item 5>
Surface Pro 4
`` Surface Pro 4 review : Yes , it can really replace your laptop '' . Engadget.com . Retrieved 13 November 2015 . Jump up ^ Davies , Chris ( 21 October 2015 )
. `` Surface Pro 4 Review '' . SlashGear.com . Retrieved 13 November 2015 . Jump up ^ Osborne , Joe ( 8 November 2015 ) . `` Microsoft Surface Pro 4 review '' .
TechRadar.com . Retrieved 17 November 2015 .
</item 5>

<item 6>
The text lists Windows/DOS commands for navigation, file and disk management, processes, registry, environment, contents, scripting, networking, maintenance,
boot, development, and help. Windows Defender is Microsoft’s built-in security software: initially a free antispyware product based on GIANT AntiSpyware, it
became generally available in 2006, gained antivirus protection in Windows 8, and is enabled by default unless third-party antivirus is installed. Features
include real-time and download scanning, periodic scans
</item 6>

<item 7>
Surface Pro 4
( hide ) Surface Pro 4 Configuration Options Price Tier ( USD ) CPU Integrated GPU RAM Internal Storage 899 Intel Core m3 - 6Y30 ( 0.9 to 2.2 GHz ) HD 515 4 GB
128 GB 999 Intel Core i5 - 6300U ( 2.4 to 3.0 GHz ) HD 520 1299 8 GB 256 GB 1499 16 GB 1699 8 GB 512 GB 1899 16 GB 1599 Intel Core i7 - 6650U ( 2.2 to 3.4 GHz )
Iris 540 8 GB 256 GB 1799 16 GB 2199 512 GB 2699 1 TB Software ( edit ) All Surface Pro 4 models come with a 64 - bit version of Windows 10 Pro and a Microsoft
Office 30 - day trial . Windows 10 comes pre-installed with Mail , Calendar , People , Xbox ( app ) , Photos , Movies and TV , Groove , and Microsoft Edge .
With Windows 10 the Tablet mode is available when the Type Cover is detached from the device .
</item 7>

<item 8>
Surface Pro 4
Microsoft subsequently developed a fix that was made available on February 17 , 2016 . Features ( edit ) Hardware ( edit ) The Surface Pro 4 is the same size as
the Surface Pro 3 , but has a thinner screen bezel which allows for a display of a slightly greater size of 12.3 inches ( 31 cm ) . The screen resolution is
also greater than the Surface Pro 3 's , at 2736x1824 at 267 PPI , with the same aspect ratio of 3 : 2 and 10 - point multi-touch . The chassis is 0.03 inches (
0.76 mm ) thinner and 0.03 pounds ( 14 g ) lighter than the Surface Pro 3 . The cooling system of the 2 - in - 1 has been redesigned and dubbed hybrid liquid
cooling system . It includes heat pipes with a flowing liquid , which is meant to avoid the use of the internal fan when the device is used for less demanding
tasks such as web browsing .
</item 8>

<item 9>
Surface Pro 4
designed , developed , marketed , and produced by Microsoft . The Surface Pro 4 was announced on October 6 , 2015 alongside the Surface Book . In the U.S. and
Canada , the Surface Pro 4 was released on October 26 , 2015 . The Surface Pro 4 is an update over its predecessor , featuring Skylake CPUs , more RAM and SSD
options and a 12.3 - inch display with a greater resolution . At the same time , the device is compatible with most of its predecessor 's accessories . Contents
( hide ) 1 History 2 Features 2.1 Hardware 2.2 Software 2.3 Accessories 3 Issues 4 Reception 5 Timeline 6 References History ( edit ) The Surface Pro 4 was
announced on October 6 , 2015 alongside the Surface Book . Both devices were available for pre-order the following day and available for customers beginning on
October 26 , 2015 . The device initially exhibited failure to sleep properly , which drained the battery very quickly . Microsoft subsequently developed a fix
that was made available on February 17 , 2016 .
</item 9>

<item 10>
Surface Pro 4
The common traits , inherited from the previous generation device , are a continuous kickstand , magnesium casing with a silver - colored back side , 802.11 a /
b / g / n / ac Wi - Fi radio , Bluetooth 4.0 Low Energy , full - size USB 3.0 port , microSD card reader , headset jack , Mini DisplayPort , Cover Port , and a
renamed SurfaceConnect , a port on the side to connect a wall charger , Docking Station or Surface Dock accessories .
</item 10>

<item 11>
Surface Pro 4
Thompson ( Chairman ) Satya Nadella ( CEO ) Dina Dublon Maria Klawe David Marquardt Charles Noski Helmut Panke Mason Morfit John W. Stanton Senior leadership
team Satya Nadella ( CEO ) Scott Guthrie Amy Hood ( CFO ) Terry Myerson Harry Shum Phil Spencer Corporate VPs Gabe Aul ( VP ) Joe Belfiore Richard Rashid ( SVP
) S. Somasegar ( SVP ) Divisions Engineering groups Mobile Skype unit Digital Crimes Unit Garage Press Research Studios . NET Foundation Outercurve Foundation
Estates Microsoft Redmond campus Microsoft Talo Microsoft Algeria Microsoft Egypt Microsoft India Microsoft Japan Product families Operating systems Windows
Software Office Servers Visual Studio Hardware HoloLens Surface Xbox Web properties Azure Bing Channel 9 CodePlex Developer Network MSN Mixer Office.com
OneDrive Outlook.com Store TechNet Conferences Build Inspire MIX PDC TechEd WinHEC Campaigns Where do you want to go today ?
</item 11>

<item 12>
Surface Pro 4
Jump up ^ `` ARK Intel Core i5 Specifications '' . Jump up ^ `` ARK Intel Core i7 Specifications '' . ^ Jump up to : `` Surface Pro 4 -- Power Through Your Day
'' . October 6 , 2015 . Jump up ^ Surface Pro 5 release date , news and rumors Jump up ^ Microsoft Unveils the Surface Pro 4 With a 12.3 - inch Display Jump up
^ Surface Pro 4 , Surface Book ' sleep ' fix coming soon ( early 2016 ) Jump up ^ Microsoft Patches Surface Book And Surface Pro 4 Sleep Issue Jump up ^ ``
Surface Pro 4 tablet models '' . November 5 , 2015 . Jump up ^ Heslip , Ken ( 6 October 2015 ) . `` Microsoft 's new Surface Pen now available for pre-order ''
. WinBeta . Jump up ^ Guim , Mark ( 22 October 2015 ) . `` 3 essential shortcuts you should know for the new Surface Pen '' . Windows Central . Jump up ^
Coppock , Mark ( 16 December 2015 ) .
</item 12>

<item 13>
Surface Pro 4
Although Surface Pro 4 is backward compatible with Type Cover accessory of Surface Pro 3 , an attachable keyboard which doubles as a screen protector , the
Surface Pro 4 Type Cover has been announced with and without a fingerprint ID sensor . The new Type Cover is thinner and lighter than its predecessor , has
improved magnetic stability for lap use , a mechanical keyboard with improved key spacing , as well as a larger touchpad . An updated version of Surface Pen is
included with the Surface Pro 4 , which has 1024 levels of pressure sensitivity and is heavier with a rubberized tip . However , the new pen has only one button
on the side rather than the previous pen 's two . There is a eraser on the end that doubles as a button , which may perform different tasks , like opening the
OneNote app or activating Cortana , and can be customized using the Surface App . Issues ( edit ) The Surface Pro 4 is known to have wide spread flicker issues
with the display named as Flickergate after the independent website flickergate.com which was sat up by the affected users after getting no fix from Microsoft .
</item 13>

<item 14>
Microsoft’s fourth-generation Surface Pro is a detachable 2-in-1 announced October 6 and released October 26, 2015, starting at $899. It runs Windows 10 Pro and
offers 6th-generation Intel Core m3, i5, or i7 processors, 4–16 GB RAM, and 128 GB–1 TB storage. Its 12.3-inch, 2736×1824 touchscreen fits a chassis similar to
the Pro 3; it
</item 14>

<item 15>
Surface Pro 4
256 GB , 512 GB , or 1 TB Display 12.3 inches ( 31 cm ) 2736x1824 ( 267ppi ) PixelSense display with 3 : 2 aspect ratio Graphics m3 : Intel HD graphics 515 i5 :
Intel HD graphics 520 i7 : Intel Iris 540 graphics 292.1 millimetres ( 11.50 in ) ( width ) 201.42 millimetres ( 7.930 in ) ( height ) 8.45 millimetres ( 0.333
in ) ( depth ) Weight m3 : 766 grams ( 1.689 lb ) i5 : 786 grams ( 1.733 lb ) i7 : 786 grams ( 1.733 lb ) Predecessor Surface Pro 3 Successor Surface Pro ( 5th
generation ) This article is part of a series on the Microsoft Surface Surface Surface Pro Pro 2 Pro 3 Pro 4 Pro ( 2017 ) Surface Book Surface Laptop Surface
Studio Surface Hub Accessories Surface Pen Covers Dock Dial The Surface Pro 4 is the fourth - generation Surface - series 2 - in - 1 detachable , designed ,
developed ,
</item 15>

<item 16>
Windows Defender
NET Framework Universal Windows Platform Windows Mixed Reality Windows Runtime WinUSB Games Solitaire Collection Discontinued Games 3D Pinball Chess Titans
FreeCell Hearts InkBall Hold ' Em Purble Place Reversi Spider Solitaire Solitaire Tinker Apps ActiveMovie Anytime Upgrade Address Book Backup and Restore
Cardfile CardSpace Contacts Desktop Gadgets Diagnostics DriveSpace DVD Maker Easy Transfer Fax File Manager Food & Drink Help and Support Center Health &
Fitness HyperTerminal Internet Explorer Journal Media Center Meeting Space Messaging Messenger Mobile Device Center Movie Maker MSN Dial - up NetMeeting
NTBackup Outlook Express Travel Photo Gallery Photo Viewer Program Manager Steps Recorder WinHelp Write Others ScanDisk File Protection Media Control Interface
Next - Generation Secure Computing Base POSIX subsystem Interix Video for Windows Windows SideShow Windows Services for UNIX Windows System Assessment Tool
WinFS Spun off to Microsoft Store DVD Player Hover ! Mahjong Minesweeper Antivirus software Companies Major Agnitum Avast Software AVG Technologies Avira
Bitdefender Comodo Dr.
</item 16>

<item 17>
Surface Pro 4
com LinkedIn LinkExchange Lionhead Studios Maluuba Massive Incorporated Mobile Data Labs Mojang Nokia Devices and Services Onfolio Pando Networks Perceptive
Pixel PlaceWare Powerset ProClarity Rare Revolution Analytics ScreenTonic Secure Islands Simplygon Skype Sunrise Atelier SwiftKey Winternals Software Teleo
Telekinesys Research Tellme Networks Twisted Pixel Games Vermeer Technologies Visio Corporation Vivaty VoloMetrix VXtreme WebTV Networks Xamarin Yammer Yupi
Portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Surface_Pro_4&oldid=823914317 '' Categories : Microsoft Surface Tablet computers introduced
in 2015 2 - in - 1 PCs Talk Contents About Wikipedia فارسی 한국어 Türkçe 中文 Edit links This page was last edited on 4 February 2018 , at 05 : 05 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
Surface Pro 4
Microsoft 's spokesperson acknowledged the issue stating : `` We are aware that some customers have experienced a screen flicker on Surface Pro 4 and are
monitoring the situation closely . Customers impacted by this should contact Microsoft support . '' Microsoft has stated that bad batteries , pens and Type
Covers may be repaired under warranty . Reception ( edit ) The Surface Pro 4 received generally positive reviews from technology critics . Most praise a sharper
and larger display compared to the one found in the predecessor , redesigned cooling system , improved technical specifications , and an improved Type Cover .
The common disadvantages found by reviewers were that the Type Cover is still a separate purchase , the relatively modest performance of the Intel Core m3 chip
, and modest battery life . Timeline ( edit ) Source : Microsoft Devices Blog References ( edit ) Jump up ^ `` Microsoft Surface Pro 4 announced with new
Surface Pen , starts at $899 '' . The Verge . Jump up ^ `` Here are the details of the Surface Book and Surface Pro 4 chips , and why they matter '' . Jump up ^
`` ARK Intel Core m3 Specifications '' . Jump up ^ `` ARK Intel Core i5 Specifications '' .
</item 18>

<item 19>
Surface Pro 4
All Surface Pro 4 models feature 6th - generation Skylake Intel Core processors -- m3 , i5 or i7 -- which are more powerful and run cooler over its Intel Core
Haswell predecessors found in the Surface Pro 3 and 2 . The maximum clock rate of the most powerful CPU option ( i7 - 6650U ) is also greater at 2.2 GHz , with
up to 3.4 GHz in the Turbo Boost mode . The m3 - powered model is completely fanless . RAM and SSD options available are 4 , 8 , 16 GB and 128 , 256 , 512 ,
1024 GB respectively ; the top options are two times as capacious compared to top options of the Surface Pro 4 's two recent predecessors .
</item 19>

<item 20>
Surface Pro 4
With Windows 10 the Tablet mode is available when the Type Cover is detached from the device . In this mode , all windows are opened full - screen and the
interface becomes more touch - centric . The device also has a Windows Hello - compatible camera . It combines the use of a regular and infrared cameras to
authenticate the user . Accessories ( edit ) The Surface Pro 4 is backward compatible with all accessories of its predecessor . At the Windows 10 Devices Event
on 6 October , 2015 , alongside new Surface 2 - in - 1s , new accessories were announced . The Surface Dock is a redesigned docking accessory in a brick form
factor . It is compatible with all past and future Surface models with a SurfaceConnect side port , previously used to connect a wall charger or Docking Station
accessory : Surface Pro 3 , 4 and Surface Book . The Surface Dock will have 2 Mini DisplayPorts , 1 Gigabit Ethernet , 4 USB 3.0 , and 1 audio out ports .
</item 20>
=== END ITEM id=84f2bb9c9a578841 ===

=== ITEM id=5efc35227cdc1020 ===
Gold sentences and facts:
Sentence 0: A '' Time for Choosing Speech '' Play media In support of Goldwater , Reagan delivers the address , A Time for Choosing . The speech launches Reagan to national prominence . Date October 27 , 1964 ( 1964 - 10 - 27 ) Duration 29 : 33 Location Los Angeles County , California , U.S. Also known as `` The Speech '' Type Televised campaign speech Participants Ronald Reagan Website Video clip , audio , transcript
  Fact 0.0: The speech 'A Time for Choosing' is also known as 'The Speech'.
  Fact 0.1: The speech 'A Time for Choosing' is a televised campaign speech.
  Fact 0.2: Ronald Reagan delivers the address 'A Time for Choosing' in support of Barry Goldwater.
  Fact 0.3: The speech launches Reagan to national prominence.
  Fact 0.4: The speech is dated October 27, 1964.
  Fact 0.5: The speech runs 29 minutes and 33 seconds.
  Fact 0.6: The speech was held in Los Angeles County, California, U.S.
  Fact 0.7: The participant in the speech is Ronald Reagan.
  Fact 0.8: A video clip, audio, and a transcript of the speech are available on a website.
Sentence 1: Many versions of the speech exist , since it was altered over many weeks . Contrary to popular belief , however , the speech was not given at the 1964 Republican National Convention in San Francisco , California as a nomination speech for presidential candidate Senator Barry Goldwater ; Richard Nixon gave that nomination speech . Reagan , though he campaigned for Goldwater , did not use `` A Time for Choosing '' until October 27 , 1964 , when it was part of a pre-recorded television program , Rendezvous with Destiny . In his autobiography , An American Life , Reagan recalled going to bed that night `` hoping I had n't let Barry down . ''
  Fact 1.0: Many versions of the speech exist.
  Fact 1.1: The speech was altered over many weeks.
  Fact 1.2: Contrary to popular belief, the speech was not given at the 1964 Republican National Convention in San Francisco, California, as a nomination speech for presidential candidate Barry Goldwater.
  Fact 1.3: Richard Nixon gave the nomination speech for Goldwater at the 1964 Republican National Convention.
  Fact 1.4: Reagan campaigned for Goldwater.
  Fact 1.5: Reagan did not use 'A Time for Choosing' until October 27, 1964.
  Fact 1.6: On October 27, 1964, the speech was part of a pre-recorded television program called Rendezvous with Destiny.
  Fact 1.7: In his autobiography, An American Life, Reagan recalled going to bed that night hoping he had not let Barry down.

Retrieved items:
<item 1>
Gerald Ford
Jump up ^ Shabecoff , Philip . `` 160,000 Mark Two 1775 Battles ; Concord Protesters Jeer Ford -- Reconciliation Plea '' , The New York Times , April 20 , 1975
, p. 1 . Jump up ^ Shabecoff , Philip . `` Ford , on Bicentennial Trip , Bids U.S. Heed Old Values '' , The New York Times , April 19 , 1975 , p. 1 . Jump up ^
`` 1976 Presidential Debates '' . CNN . Retrieved September 28 , 2011 . Jump up ^ Lehrer , Jim ( 2000 ) . `` 1976 : No Audio and No Soviet Domination '' .
Debating Our Destiny . PBS . Retrieved March 31 , 2007 . Jump up ^ `` Presidential Election 1976 States Carried '' . multied.com . Retrieved December 31 , 2006
. Jump up ^ `` Jimmy Carter '' . U.S. Inaugural Addresses . Bartleby.com . January 20 , 1977 .
</item 1>

<item 2>
A Time for Choosing
Santa Barbara , California : ABC - CLIO , 2009 . p. 384 Jump up ^ Cannon , Lou ( June 6 , 2004 ) . `` Actor , Governor , President , Icon '' . The Washington
Post . p . A01 . Retrieved January 26 , 2008 . Jump up ^ Cannon ( 2001 ) , p. 36 Jump up ^ Peter Schweizer ; Wynton C. Hall ( 2007 ) . Landmark Speeches of the
American Conservative Movement . Texas A&M University Press . p. 42 . Retrieved April 26 , 2012 . Further reading ( edit ) Bimes , Terri . `` Ronald Reagan and
the New Conservative Populism . '' ( Institute of Governmental Studies , 2002 ) . online Friedenberg , Robert V. ( 2002 ) . Notable Speeches in Contemporary
Presidential Campaigns . Greenwood . pp. 143ff . Kiewe , Amos , Davis W. Houck , and Davis L. Houck .
</item 2>

<item 3>
A Time for Choosing
audio , and video of the broadcast Analysis of `` The Speech '' , The History Channel ( hide ) Ronald Reagan 40th President of the United States ( 1981 -- 1989
) 33rd Governor of California ( 1967 -- 1975 ) Life and politics Birthplace Pitney Store Boyhood home Rancho del Cielo Filmography Presidential Library Death
and state funeral Political positions Governship of California Namesakes and memorials Presidency First inauguration Second inauguration Domestic policy
Economic policy Economic Recovery Tax Act of 1981 Tax Reform Act of 1986 Assassination attempt Strategic Defense Initiative Foreign policy Reagan Doctrine Cold
War 1st term 2nd term 1985 Geneva Summit 1986 Reykjavík Summit INF Treaty 1987 Washington Summit 1988 Moscow Summit Invasion of Grenada Iran -- Contra affair
International trips The Grace Commission Cabinet Federal judicial appointments Supreme Court controversies Administration scandals `` We begin bombing in five
minutes '' Speeches Ronald Reagan Speaks Out Against Socialized Medicine `` A Time for Choosing '' Reagan 's Neshoba County Fair `` states ' rights '' speech
First inaugural address Second inaugural address `` Ash heap of history '' `` Evil empire '' `` Tear down this wall ! ''
</item 3>

<item 4>
Gerald Ford
: Zable 1988 : Not presented 1989 : Ebert 1990 : Reagan 1991 : Gibson 1992 : Kemp 1993 : Alexander 1994 : Johnson 1995 : Mathias 1996 : Wooden 1997 : Payne 1998
: Dole 1999 : Richardson 2000 : Staubach 2001 : Cohen 2002 : Shriver 2003 : de Varona 2004 : Page 2005 : Ride 2006 : Kraft 2007 : Tagliabue 2008 : Glenn 2009 :
Albright 2010 : Mitchell 2011 : Dunwoody 2012 : Allen 2013 : Dungy 2014 : Mills 2015 : Jackson 2016 : Ueberroth 2017 : Brooke - Marciniak National Football
Foundation Gold Medal winners 1958 : Dwight D. Eisenhower 1959 : Douglas MacArthur 1960 : Herbert Hoover & Amos Alonzo Stagg 1961 : John F. Kennedy 1962 : Byron
`` Whizzer '' White 1963 : Roger Q. Blough 1964 : Donold B.
</item 4>

<item 5>
Gerald Ford
fireworks display on the Fourth of July was presided over by the President and televised nationally . On July 7 , 1976 , the President and First Lady served as
hosts at a White House state dinner for Queen Elizabeth II and Prince Philip of the United Kingdom , which was televised on the Public Broadcasting Service
network . The 200th anniversary of the Battles of Lexington and Concord in Massachusetts gave Ford the opportunity to deliver a speech to 110,000 in Concord
acknowledging the need for a strong national defense tempered with a plea for `` reconciliation , not recrimination '' and `` reconstruction , not rancor ''
between the United States and those who would pose `` threats to peace '' . Speaking in New Hampshire on the previous day , Ford condemned the growing trend
toward big government bureaucracy and argued for a return to `` basic American virtues '' . Ford ( at right ) and Jimmy Carter in a debate on September 23 ,
1976 . Democratic nominee and former Georgia governor Jimmy Carter campaigned as an outsider and reformer , gaining support from voters dismayed by the
Watergate scandal and Nixon pardon . After the Democratic National Convention , he held a huge 33 - point lead over Ford in the polls .
</item 5>

<item 6>
A Time for Choosing
A Time for Choosing - wikipedia A Time for Choosing Jump to : navigation , search A '' Time for Choosing Speech '' Play media In support of Goldwater , Reagan
delivers the address , A Time for Choosing . The speech launches Reagan to national prominence . Date October 27 , 1964 ( 1964 - 10 - 27 ) Duration 29 : 33
Location Los Angeles County , California , U.S. Also known as `` The Speech '' Type Televised campaign speech Participants Ronald Reagan Website Video clip ,
audio , transcript This article is part of a series about Ronald Reagan Electoral history Political positions Early life Career Films Public image Governor of
California Governorship 1976 General election Primaries Convention 40th President of the United States Presidency Timeline Policies Domestic Reaganomics Foreign
Reagan Doctrine International trips Appointments Cabinet Judicial appointments First Term Campaign for the Presidency 1980 general election Primaries Convention
1st inauguration Assassination attempt Invasion of Grenada Cold War Second Term Re-election campaign 1984 general election Primaries Convention 2nd inauguration
Cold War Libya bombing Challenger disaster Iran -- Contra affair `` Tear down this wall ! ''
</item 6>

<item 7>
United States Bill of Rights
Speech rights were expanded significantly in a series of 20th - and 21st - century court decisions that protected various forms of political speech , anonymous
speech , campaign financing , pornography , and school speech ; these rulings also defined a series of exceptions to First Amendment protections . The Supreme
Court overturned English common law precedent to increase the burden of proof for libel suits , most notably in New York Times Co. v. Sullivan ( 1964 ) .
Commercial speech is less protected by the First Amendment than political speech , and is therefore subject to greater regulation . The Free Press Clause
protects publication of information and opinions , and applies to a wide variety of media . In Near v. Minnesota ( 1931 ) and New York Times v. United States (
1971 ) , the Supreme Court ruled that the First Amendment protected against prior restraint -- pre-publication censorship -- in almost all cases . The Petition
Clause protects the right to petition all branches and agencies of government for action . In addition to the right of assembly guaranteed by this clause , the
Court has also ruled that the amendment implicitly protects freedom of association .
</item 7>

<item 8>
49th Academy Awards
Hank Hank Simms Announcer of the 49th annual Academy Awards Mirisch , Walter Walter Mirisch ( AMPAS President ) Gave opening remarks welcoming guests to the
awards ceremony Chase , Chevy Chevy Chase Explains the voting rules to the public O'Neal , Tatum Tatum O'Neal Presenter of the award for Best Supporting Actor
Feldman , Marty Marty Feldman Presenter of the Short Films Awards Scheider , Roy Roy Scheider Presenter of the Special Achievement Award Keller , Marthe Marthe
Keller Presenter of the award for Best Art Direction Ali , Muhammad Muhammad Ali Sylvester Stallone Presenters of the award for Best Supporting Actress Holden ,
William William Holden Presenter of the award for Best Film Editing Skelton , Red Red Skelton Presenter of the award for Best Sound Tyson , Cicely Cicely Tyson
Presenter of the Irving G. Thalberg Memorial Award to Pandro S. Berman Sutherland , Donald Donald Sutherland Presenter of the award for Best Cinematography
Bailey , Pearl Pearl Bailey Presenter of the award for Best Foreign Language Film Ann - Margret Presenter of the Music Awards Hellman , Lillian Lillian Hellman
Presenter of the Documentary Awards Diamond ,
</item 8>

<item 9>
A Time for Choosing
Family Jack Reagan ( father ) Nelle Wilson Reagan ( mother ) Neil Reagan ( brother ) Jane Wyman ( first wife ) Nancy Reagan ( second wife ) Maureen Reagan (
daughter ) Michael Reagan ( adopted son ) Patti Davis ( daughter ) Ron Reagan ( son ) Rex ( dog ) ← Jimmy Carter George H.W. Bush → Book Retrieved from ``
https://en.wikipedia.org/w/index.php?title=A_Time_for_Choosing&oldid=805876525 '' Categories : Speeches by Ronald Reagan 1964 speeches United States
presidential election , 1964 Hidden categories : All articles with unsourced statements Articles with unsourced statements from March 2016 Articles containing
video clips Talk Contents About Wikipedia Deutsch עברית Português Scots Simple English Edit links This page was last edited on 18 October 2017 , at 05 : 38 .
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 9>

<item 10>
Ronald Reagan delivered “A Time for Choosing,” also called “The Speech,” on October 27, 1964, in a prerecorded televised program supporting Republican
presidential candidate Barry Goldwater—not at the Republican convention. He argued for limited government and individual freedom, warning that government
control of the economy threatens liberty. The address raised $1 million for Goldwater and brought Reagan national prominence, launching his political career.
Although Goldwater lost decisively, Reagan was elected California governor in 1966
</item 10>

<item 11>
Gerald Ford
Time . Retrieved September 16 , 2009 . Jump up ^ Ford , Gerald ( May 23 , 2001 ) . `` Address by President Gerald R. Ford , May 23 , 2001 '' . United States
Senate . Retrieved December 30 , 2006 . Jump up ^ Jackson , Harold ( December 27 , 2006 ) . `` Guardian newspaper obituary '' . The Guardian . London .
Retrieved December 30 , 2006 . Jump up ^ Reeves , Richard ( 1975 ) . A Ford , not a Lincoln . Jump up ^ James Midgley ; Michelle Livermore ( 2008 ) . The
Handbook of Social Policy . SAGE . p. 162 . ISBN 1 - 4129 - 5076 - 7 . Jump up ^ Hoff , Joan ( 1995 ) . Nixon Reconsidered . Basic Books . p. 69 . ISBN 0 - 465
- 05105 - 7 . Jump up ^ `` Gerald R. Ford 's Remarks Upon Taking the Oath of Office as President '' .
</item 11>

<item 12>
President of the United States
The New York Times . Retrieved November 8 , 2009 . There is the small , minority - owned firm with deep ties to President Obama 's Chicago backers , made
eligible by the Federal Reserve to handle potentially lucrative credit deals . ' I want to know how these firms are picked and who picked them , ' Mr. Wilson ,
the group 's president , tells his eager researchers . Jump up ^ See : Peabody , Bruce G. ; Gant , Scott E. ( 1999 ) . `` The Twice and Future President :
Constitutional Interstices and the Twenty - Second Amendment '' . Minnesota Law Review . Minneapolis , MN : Minnesota Law Review . 83 ( 565 ) . ; alternatively
, see : Albert , Richard ( 2005 ) . `` The Evolving Vice Presidency '' . Temple Law Review . Philadelphia , PA : Temple University of the Commonwealth System of
Higher Education . 78 ( 811 , at 856 -- 9 ) . Jump up ^ See GPO Annotated U.S. Constitution , 2002 Ed .
</item 12>

<item 13>
A Time for Choosing
A shining city on a hill : Ronald Reagan 's economic rhetoric , 1951 -- 1989 ( Greenwood , 1991 ) Perlstein , Rick ( 2009 ) . Before the Storm : Barry Goldwater
and the Unmaking of the American Consensus . Nation Books . pp. 509ff . Ritter , Kurt W. `` Ronald Reagan and ' the speech ' : The rhetoric of public relations
politics . '' Western Journal of Communication ( 1968 ) 32 # 1 pp. 50 -- 58 External links ( edit ) Wikisource has original text related to this article : A
Time for Choosing Ronald Reagan , `` A time for choosing '' ( 1964 ) Online Transcript , audio , and video of the broadcast Analysis of `` The Speech '' ,
</item 13>

<item 14>
A Time for Choosing
In his autobiography , An American Life , Reagan recalled going to bed that night `` hoping I had n't let Barry down . '' Speaking for Goldwater , Reagan
stressed his belief in the importance of smaller government . In the speech , he revealed his ideological motivation : `` The Founding Fathers knew a government
ca n't control the economy without controlling people . And they knew when a government sets out to do that , it must use force and coercion to achieve its
purpose . So we have come to a time for choosing . '' He also said , `` You and I are told we must choose between a left or right , but I suggest there is no
such thing as a left or right . There is only an up or down . Up to man 's age - old dream -- the maximum of individual freedom consistent with law and order --
or down to the ant heap of totalitarianism . '' The speech raised $1 million for Goldwater 's campaign , and is considered the event that launched Reagan 's
political career . Aftermath ( edit ) To this day , `` The Speech '' is considered one of the most effective ever made on behalf of a candidate .
</item 14>

<item 15>
Gerald Ford
UPI.com . Retrieved November 4 , 2011 . Jump up ^ Ford , Gerald ( September 8 , 1974 ) . `` Gerald R. Ford Pardoning Richard Nixon '' . Great Speeches
Collection . The History Place . Retrieved December 30 , 2006 . ^ Jump up to : Shane , Scott ( December 29 , 2006 ) . `` For Ford , Pardon Decision Was Always
Clear - Cut '' . The New York Times . p . A1 . Retrieved September 8 , 2009 . Jump up ^ `` Ford Testimony on Nixon Pardon -- C - SPAN Video Library '' .
C-spanvideo.org . October 17 , 1974 . Retrieved December 30 , 2012 . Jump up ^ `` Sitting presidents and vice presidents who have testified before congressional
committees '' ( PDF ) . Senate.gov. 2004 . Retrieved November 22 , 2015 . Jump up ^ `` Fred Barnes on Conversations with Bill Kristol '' .
</item 15>

<item 16>
A Time for Choosing
State of the Union : 1982 1984 1985 1986 Books Where 's the Rest of Me ? ( 1965 autobiography ) ( with Richard G. Hubler ) An American Life ( 1990 autobiography
) ( with Robert Lindsey ) The Reagan Diaries ( 2007 ) ( edited by Douglas Brinkley ) Elections California gubernatorial election , 1966 1970 Republican Party
presidential primaries , 1968 1976 1980 1984 Republican National Convention 1968 1976 1980 1984 Ronald Reagan presidential campaign , 1980 `` There you go again
'' `` Make America Great Again '' United States presidential election , 1976 1980 1984 `` Morning in America '' `` Bear in the woods '' Popular culture In
fiction In music U.S. Postage stamps The Day Reagan Was Shot ( 2001 film ) The Reagans ( 2003 film ) Reagan ( 2011 documentary ) The Butler ( 2013 film )
Killing Reagan ( 2016 film ) `` What would Reagan do ? ''
</item 16>

<item 17>
The passage cites the *United States Bill of Rights* and *West Virginia State Board of Education v. Barnette* (1943), which held that fundamental rights—such as
free speech, worship, and assembly—must remain beyond majority vote and electoral outcomes. It also references *Obergefell v. Hodges* (2015) and the National
Archives’ Bill of Rights transcript.
</item 17>

<item 18>
A bibliography of works by and about Gerald and Betty Ford includes Ford’s *Selected Speeches* (1973), *A Time to Heal* (1979), *Humor and the Presidency*
(1987), and *Portrait of the Assassin* (1965), plus a National Archives volume and Shapell Foundation autograph letters. Betty Ford’s *The Times of My Life*
(1978) and books by John Casserly, John Coyne, Thomas DeFrank, and
</item 18>

<item 19>
A Time for Choosing
INF Treaty Post-Presidency Presidential Library Medal of Freedom Bibliography An American Life The Reagan Diaries Alzheimer 's diagnosis State funeral Legacy
Speeches and debates `` A Time for Choosing '' Reagan Era Reagan Award `` A Time for Choosing '' , also known as `` The Speech '' , was a speech presented
during the 1964 U.S. presidential election campaign by future president Ronald Reagan on behalf of Republican candidate Barry Goldwater . The speech launched
Reagan into national prominence . Contents ( hide ) 1 Background 2 Aftermath 3 References 4 Further reading 5 External links Background ( edit ) Many versions
of the speech exist , since it was altered over many weeks . Contrary to popular belief , however , the speech was not given at the 1964 Republican National
Convention in San Francisco , California as a nomination speech for presidential candidate Senator Barry Goldwater ; Richard Nixon gave that nomination speech .
Reagan , though he campaigned for Goldwater , did not use `` A Time for Choosing '' until October 27 , 1964 , when it was part of a pre-recorded television
program , Rendezvous with Destiny .
</item 19>

<item 20>
A Time for Choosing
Nevertheless , Barry Goldwater lost the election by one of the largest margins in history . Soon afterwards , Reagan was asked to run for Governor of California
; he ran for office and won election in 1966 . Reagan was later dubbed the `` Great Communicator '' in recognition of his effective oratory skills . References
( edit ) Jump up ^ Reagan , Ronald ( 1990 ) . An American Life : The Autobiography . New York City : Simon & Schuster . p. 143 . ISBN 0671691988 . Retrieved 31
March 2014 . When it was over , the others in the room said I had done well . But I was still nervous about it and , when I went to bed , I was hoping I had n't
let Barry down ^ Jump up to : `` A Time for Choosing '' . PBS . Retrieved April 17 , 2007 . Jump up ^ Richard A. Harris , Daniel J. Tichenor . A History of the
U.S. Political System : Ideas , Interests , and Institutions , Volume 1 . Santa Barbara , California : ABC - CLIO , 2009 .
</item 20>
=== END ITEM id=5efc35227cdc1020 ===
