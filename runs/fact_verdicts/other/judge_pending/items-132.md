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

=== ITEM id=efa9032d677f57ac ===
Gold sentences and facts:
Sentence 0: The official music video for the song was directed by P.R. Brown and produced by Steve Lamar . The video was filmed along the Californian coast at The Inn at Newport Ranch , a resort and cattle ranch to the north of San Francisco . It features Brown and his duet partner Lauren Alaina singing along the coast . It was released on May 14 , 2017 . An earlier lyric video was first released on May 4 , 2017 , and shows Brown and Alaina cruising down a road .
  Fact 0.0: The official music video for the song was directed by P.R. Brown.
  Fact 0.1: The official music video for the song was produced by Steve Lamar.
  Fact 0.2: The video was filmed along the Californian coast at The Inn at Newport Ranch.
  Fact 0.3: The Inn at Newport Ranch is a resort and cattle ranch.
  Fact 0.4: The Inn at Newport Ranch is north of San Francisco.
  Fact 0.5: The video features Brown and his duet partner Lauren Alaina singing along the coast.
  Fact 0.6: The video was released on May 14, 2017.
  Fact 0.7: An earlier lyric video was first released on May 4, 2017.
  Fact 0.8: The earlier lyric video shows Brown and Alaina cruising down a road.

Retrieved items:
<item 1>
21 Guns (song)
After spending the previous week at number 3 , the video peaked at number one on VH1 Top 20 Countdown on August 22 , 2009 and again on September 19 , 2009 . It
also won `` Best Rock Video '' , `` Best Direction in a Video '' and `` Best Cinematography in a Video '' for the 2009 MTV Video Music Awards . The video takes
place with the band and the album 's two protagonists Christian ( Josh Boswell ) and Gloria ( Lisa Stelly ) taking refuge in a white room after robbing a bank .
The police arrive outside the room and open fire through the window , to the couple 's terror . As bullets rain through the room , the band continues playing .
Gloria picks up the phone and throws it into a fish tank . As the bullets continue to fly and tear apart the room , Christian and Gloria become calm and walk
toward each other , unharmed by the bullets . They embrace and kiss as the room goes dark , recreating the 21st Century Breakdown cover art . As the song ends ,
the room lights up again , and they are still uninjured .
</item 1>

<item 2>
Stranger Things
Director of photography Tim Ives shot the first season with Leica lens and the 6K Red Scarlet Dragon to `` make sure that our images had the soft and round
tones that are in ' 80s films '' ; this is achieved through digital image processing . Ives said that these cameras allow them to create an adaptable quality to
the recorded film that is adaptable to a wide range of viewing experiences , including support for newer and future television technologies such as high dynamic
range video that was just becoming adopted at the time of filming . Filming for the second season began on November 7 , 2016 , once again in and around the
Atlanta Metro area . While parts of Season 2 were set in Pittsburgh , Pennsylvania , these were actually filmed in downtown Atlanta , with skylines of
Pittsburgh added in post-production . Andrew Stanton , director of Pixar 's Finding Nemo and WALL - E , directed the fifth and sixth episodes of the second
season . Levy stated that Stanton was a big fan of the show and called up Levy , offering his directorial abilities for the show . Rebecca Thomas directed the
seventh episode of the season .
</item 2>

<item 3>
Graph query row:
video: official music video for What Ifs
video_relationship: LOCATED_IN
filming_location: The Inn at Newport Ranch
coast_relationship: LOCATED_IN
coast: Californian coast
</item 3>

<item 4>
21 Guns (song)
rockband.com . Archived from the original on April 25 , 2010 . Retrieved July 12 , 2010 . Jump up ^ `` 21 Guns Live EP '' . GreenDay.com . September 20 , 2009 .
Archived from the original on April 13 , 2010 . Retrieved July 12 , 2010 . Jump up ^ `` 21 Guns Video '' . Green Day.com . June 5 , 2009 . Archived from the
original on June 8 , 2011 . Retrieved July 12 , 2010 . Jump up ^ `` 2009 MTV Video Music Awards Winners '' . MTV . Retrieved July 12 , 2010 . Jump up ^ `` Green
Day -- making of 21 Guns video '' . MySpace Video . June 23 , 2009 . Archived from the original on July 2 , 2009 . Retrieved July 12 , 2010 . Jump up ^ `` Press
Release '' . GreenDay.com . November 13 , 2009 .
</item 4>

<item 5>
What Ifs
Music Canada . Retrieved February 8 , 2018 . Preceded by `` Body Like a Back Road '' by Sam Hunt Billboard Hot Country Songs number - one single October 21 --
November 11 , 2017 Succeeded by `` When It Rains It Pours '' by Luke Combs Preceded by `` All the Pretty Girls '' by Kenny Chesney Billboard Country Airplay
number - one single October 28 , 2017 Kane Brown Studio albums Kane Brown ( 2016 ) EPs Closer ( 2015 ) Chapter 1 ( 2016 ) Singles `` Do n't Go City on Me '' ``
Used to Love You Sober '' `` What Ifs '' `` Heaven '' Lauren Alaina Studio albums Wildflower Road Less Traveled EPs Lauren Alaina Singles `` Like My Mother Does
'' `` Georgia Peaches '' `` Eighteen Inches '' `` Barefoot and Buckwild '' `` Next Boyfriend '' `` Road Less Traveled '' `` Doin ' Fine '' Other singles `` My
Grown Up Christmas List '' `` What Ifs '' Retrieved from `` https://en.wikipedia.org/w/index.
</item 5>

<item 6>
What Ifs
Taste of Country . ^ Jump up to : Konicki , Lisa ( February 8 , 2017 ) . `` Kane Brown 's Current Single , `` What Ifs , '' With Lauren Alaina Almost Did n't
Make The Album `` . Nash Country Daily . Jump up ^ Freeman , Jon ( December 2 , 2016 ) . `` Kane Brown on Personal New Album , Why He Wo n't Sing First Hit :
Ram Report '' . Rolling Stone . ^ Jump up to : Asker , Jim ( October 17 , 2017 ) . `` Kane Brown Becomes First Artist To Simultaneously Lead Five Country Charts
'' . Billboard . Jump up ^ `` ' What Ifs ' sheet music '' . MusicNotes.com . Retrieved 5 February 2018 . Jump up ^ Bjorke , Matt ( December 13 , 2016 ) . `` Top
30 Digital Country Singles Chart : December 13 , 2016 '' . Roughstock . Retrieved February 5 , 2017 . Jump up ^ `` Country Airplay '' . Billboard .
</item 6>

<item 7>
I Am Not a Robot
The music video starts with an unfocused view of headlights on a road . It zooms out to show Diamandis with white painted hair , and a white dress with one
feathered sleeve , on the Hollywood Walk of Fame . Diamandis walks down the street while singing the song , and blurred - face bystanders around her make way ,
stare , or go their way . Near the end , the camera shows Diamandis 's white heels and white paint on her legs . At the end , Diamandis laughs , the camera
follows her , and reveals the camera crew and the window of a shop .
</item 7>

<item 8>
What Ifs
Jump up ^ Bjorke , Matt ( January 3 , 2018 ) . `` Top 30 Country Digital Singles Chart : January 3 , 2018 '' . Roughstock . Retrieved January 14 , 2017 . ^ Jump
up to : Bjorke , Matt ( March 6 , 2018 ) . `` The Top 30 Digital Country Singles : March 5 , 2018 '' . Roughstock . Retrieved March 11 , 2018 . Jump up ^ ``
Watch Kane Brown , Lauren Alaina 's Picturesque ' What Ifs ' Video '' . Rolling Stone . May 15 , 2017 . Jump up ^ Kimble , Lindsay ( May 4 , 2017 ) . `` From
Middle School Chorus to Nashville , Kane Brown and Lauren Alaina Team Up for Duet ' What Ifs ' '' . Jump up ^ `` Kane Brown Chart History ( Canadian Hot 100 )
'' . Billboard . Retrieved October 24 , 2017 . Jump up ^ `` Kane Brown Chart History ( Canada Country ) '' . Billboard .
</item 8>

<item 9>
What Ifs
It features Brown and his duet partner Lauren Alaina singing along the coast . It was released on May 14 , 2017 . An earlier lyric video was first released on
May 4 , 2017 , and shows Brown and Alaina cruising down a road . Chart performance ( edit ) Weekly charts ( edit ) Chart ( 2017 ) Peak position Canada (
Canadian Hot 100 ) 45 Canada Country ( Billboard ) US Billboard Hot 100 26 US Country Airplay ( Billboard ) US Hot Country Songs ( Billboard ) Year - end charts
( edit ) Chart ( 2017 ) Position US Billboard Country Airplay 7 US Billboard Hot Country Songs US Billboard Hot 100 72 Certifications and sales ( edit ) Region
Certification Certified units / Sales Canada ( Music Canada ) Platinum 80,000 United States ( RIAA ) Platinum 679,000 sales figures based on certification alone
shipments figures based on certification alone References ( edit ) Jump up ^ Dukes , Billy ( January 24 , 2017 ) . `` Kane Brown ( Feat . Lauren Alaina ) , '
What Ifs ' ( Listen ) '' . Taste of Country .
</item 9>

<item 10>
What Ifs
Jump up ^ `` Country Airplay '' . Billboard . March 4 , 2017 . Jump up ^ Asker , Jim ( October 10 , 2017 ) . `` Kane Brown 's ' What Ifs ' Featuring Lauren
Alaina Tops Hot Country Songs , Stopping Sam Hunt 's Record Run '' . Billboard . Jump up ^ Bjorke , Matt ( October 17 , 2017 ) . `` Top 30 Digital Country Chart
: October 17 , 2017 '' . Roughstock . Retrieved October 17 , 2017 . ^ Jump up to : `` American single certifications -- Kane Brown -- What Ifs '' . Recording
Industry Association of America . Retrieved October 17 , 2017 . If necessary , click Advanced , then click Format , then select Single , then click SEARCH Jump
up ^ Rau , , Nate ( January 4 , 2018 ) . `` Revealed : Country music 's most listened to artists in 2017 '' . Tennessean . USA Today . Jump up ^ Bjorke , Matt (
January 3 , 2018 ) .
</item 10>

<item 11>
Flight (Grey's Anatomy)
I 've done very little greenscreen work , but it 's just a pooper . I do n't care how much you blow that fan on my face , there 's not a helicopter coming at me
. It 's really hard to manufacture the clear reality of what that is , but when you are on a mountain and you are freezing , you 're freezing . '' -- Oh 's
impressions on shooting in the mountains The episode was written by Shonda Rhimes , and directed by Rob Corn . Featured music included The Paper Kites ' ``
Featherstone '' and Feist 's ' Graveyard `` . Filming took place in Big Bear Lake , California , a location previously used in the seventh season for Yang and
Shepherd 's fishing trip . Commenting on the filming conditions , Leigh said : `` It would rain and be sunny and hot . I never died before ( on camera ) . That
sounds funny saying that . I think everyone has an emotional wellspring and that happened to be a moment where I was sprung . Everybody was very accommodating
-- the crew , cast .
</item 11>

<item 12>
What Ifs
The song was released with the album through RCA Nashville and was serviced to radio as the third single on February 6 , 2017 . Contents ( hide ) 1 Background 2
Composition 3 Commercial performance 4 Music video 5 Chart performance 5.1 Weekly charts 5.2 Year - end charts 6 Certifications and sales 7 References
Background ( edit ) The song was written by Brown with Matthew McGinn and Jordan Schmidt . The song is about a couple where the question `` what if '' is asked
repeatedly about what would happen in their relationship . It features a duet with Lauren Alaina , a school friend from Lakeview - Fort Oglethorpe High School
when he was living in Fort Oglethorpe , Georgia . According to Brown , the song was initially not intended to be a duet , he said : `` Once we decided on adding
a woman to `` What Ifs , '' I knew that I wanted Lauren to sing it , and , of course , she killed it . ''
</item 12>

<item 13>
What Ifs
According to Brown , another song was going to be used in the album , however , he was asked so much about `` What Ifs '' on social media that it was then
decided that the song should be included in the album . Composition ( edit ) The song is in the key of G minor with a moderately fast tempo of approximately 126
beats per minute . It follows the chord progression Gm - B ♭ - F. Brown 's vocals range from F - B ♭ . Commercial performance ( edit ) The song sold 6,000
downloads in the US the week the album was released on December 2 , 2016 , allowing it to chart at number 37 on the US Billboard Hot Country Songs chart . The
song first entered the US Billboard Country Airplay chart for the week of March 4 , 2017 at number 60 . It reached No. 1 on Hot Country Songs in October 2017 ,
ending the record breaking 34 - week reign of Sam Hunt 's `` Body Like a Back Road '' . The song is the first No. 1 on the chart for both Brown and Alaina .
</item 13>

<item 14>
I Am Not a Robot
Music video ( edit ) Diamandis in the music video for `` I Am Not a Robot '' The music video for `` I Am Not a Robot '' was directed by Rankin & Chris Cottam
and was released onto YouTube on 24 June 2009 . The music video features Diamandis in five scenes : one with her covered in black oil and glitter , one made -
up in black , green and pink body paint , one with diamond lips and eyelids , one with the green , pink , and black body paint smeared , and lastly just her as
her normal self . Each sequence shows Diamandis in the centre of the screen with either a starry , grey , white or black background whilst singing to the camera
. Diamandis explained in an interview on Scott Mills 's BBC Radio 1 show that the black oil reacted to her skin and it took forty minutes to rub off . It also
took her eighteen hours to get all of her make - up done for the video . An alternative version of the video was shot on Los Angeles ' Hollywood Boulevard and
released on 14 April 2010 .
</item 14>

<item 15>
What Ifs
wikipedia.org/w/index.php?title=What_Ifs&oldid=838232791 '' Categories : 2016 songs 2017 singles Kane Brown songs Lauren Alaina songs RCA Records Nashville
singles Vocal duets Song recordings produced by Dann Huff Songs written by Jordan Schmidt Billboard Hot Country Songs number - one singles Hidden categories :
Music infoboxes with deprecated parameters Articles with hAudio microformats Singlechart usages for Canada Singlechart called without song Singlechart usages
for Billboardcanadacountry Singlechart usages for Billboardhot100 Singlechart usages for Billboardcountryairplay Singlechart usages for Billboardcountrysongs
Certification Table Entry usages for Canada Certification Table Entry usages for United States Talk Contents About Wikipedia Español Edit links This page was
last edited on 25 April 2018 , at 18 : 59 . About Wikipedia
</item 15>

<item 16>
What Ifs
Jump up ^ `` Kane Brown Chart History ( Canada Country ) '' . Billboard . Retrieved November 14 , 2017 . Jump up ^ `` Kane Brown Chart History ( Hot 100 ) '' .
Billboard . Retrieved October 24 , 2017 . Jump up ^ `` Kane Brown Chart History ( Country Airplay ) '' . Billboard . Retrieved October 17 , 2017 . Jump up ^ ``
Kane Brown Chart History ( Hot Country Songs ) '' . Billboard . Retrieved October 10 , 2017 . Jump up ^ `` Country Airplay Songs -- Year - End 2017 '' .
Billboard . Retrieved December 18 , 2017 . Jump up ^ `` Hot Country Songs -- Year - End 2017 '' . Billboard . Retrieved December 18 , 2017 . Jump up ^ `` Hot
100 Songs -- Year - End 2017 '' . Billboard . Retrieved December 12 , 2017 . Jump up ^ `` Canadian single certifications -- Kane Brown -- What Ifs '' . Music
Canada .
</item 16>

<item 17>
It Ain't Me
`` It Ai n't Me '' debuted at number nine on the UK Singles Chart with first - week sales of 31,380 units , giving Kygo his second top 10 single ( after ``
Firestone '' ) in the UK and Gomez her third ( after `` Naturally '' and `` Come & Get It '' ) . It rose to number seven in its second week , selling 33,466
units . In Australia , `` It Ai n't Me '' debuted at number nine on the ARIA Singles Chart becoming both Kygo and Gomez 's first top 10 debut and highest -
charting single in the country , as well as Kygo 's second top 10 entry after `` Firestone '' and Gomez 's third following `` Good for You '' and `` We Do n't
Talk Anymore '' . Music Video ( edit ) A music video , directed by Philip R. Lopez , was released on 24 April 2017 on Kygo 's official Vevo channel . The video
revolves around a couple involved in a motorcycle accident . The boyfriend is rendered comatose . The video depicts the boyfriend 's unconscious state , with
the girlfriend dancing and singing by his bedside at the hospital .
</item 17>

<item 18>
What Ifs
The song is the first No. 1 on the chart for both Brown and Alaina . The following week , for charts dated October 28 , 2017 , `` What Ifs '' stayed at number
one , as well as topping the Country Airplay and Country Streaming Songs charts . Together with the release of the deluxe edition of the album which also
reached number on Top Country Albums , and another number one for a new track `` Heaven '' on digital sales , Brown became the first artist to have simultaneous
number ones on all five main country charts . The song was certified Platinum by the RIAA on October 2 , 2017 . It was the third most - consumed country song of
2017 , with 1,551,000 including streams ( 599,000 in pure sale ) sold in the year . It has sold 679,000 copies in the US as of March 2018 . Music video ( edit )
The official music video for the song was directed by P.R. Brown and produced by Steve Lamar . The video was filmed along the Californian coast at The Inn at
Newport Ranch , a resort and cattle ranch to the north of San Francisco .
</item 18>

<item 19>
What Ifs
What Ifs - wikipedia What Ifs Jump to : navigation , search `` What Ifs '' Single by Kane Brown featuring Lauren Alaina from the album Kane Brown Released
February 6 , 2017 ( 2017 - 02 - 06 ) Format Digital download Genre Country Length 3 : 08 Label RCA Nashville Songwriter ( s ) Kane Brown Matthew McGinn Jordan
Schmidt Producer ( s ) Dann Huff Kane Brown singles chronology `` Thunder in the Rain '' ( 2016 ) `` What Ifs '' ( 2017 ) `` Heaven '' ( 2017 ) `` Thunder in
the Rain '' ( 2016 ) `` What Ifs '' ( 2017 ) `` Heaven '' ( 2017 ) Lauren Alaina singles chronology `` Road Less Traveled '' ( 2016 ) Road Less Traveled 2016 ``
What Ifs '' ( 2017 ) What Ifs2017 `` Doin ' Fine '' ( 2017 ) Doin ' Fine 2017 `` What Ifs '' is a song recorded by American country music singer Kane Brown
featuring Lauren Alaina for his self - titled debut album .
</item 19>

<item 20>
Can't Get You Out of My Head
The music video served as an inspiration for Morley while writing his book Words and Music : the history of pop in the shape of a city . In the book , Morley ``
turned the lonely drive she ( Minogue ) made in the song 's video towards a city ( ... ) into a fictional history of music , '' referring to the opening
sequence of the music video . The critic takes a ride with Minogue through a city and encounters various musicians and artists like the ghost of Elvis Presley ,
and Madonna , Kraftwerk , and ( Ludwig ) Wittgenstein . Academics Diane Railton and Paul Weston , in their 2005 essay Naughty Girls and Red Blooded Women (
Representations of Female Heterosexuality in Music Video ) , contrasted the music video of `` Ca n't Get You Out of My Head '' with that of American singer
Beyoncé 's 2003 single `` Baby Boy . ''
</item 20>
=== END ITEM id=efa9032d677f57ac ===

=== ITEM id=aa84ae92fc904852 ===
Gold sentences and facts:
Sentence 0: Windows Defender , officially called Windows Defender Antivirus in Windows 10 Creators Update , is an anti-malware component of Microsoft Windows.It was first released as a free antispyware program download for Windows XP , shipped with Windows Vista and Windows 7 and made into a full antivirus program replacing Microsoft Security Essentials as part of Windows 8 and later versions .
  Fact 0.0: Windows Defender is an anti-malware component of Microsoft Windows.
  Fact 0.1: Windows Defender is officially called Windows Defender Antivirus in Windows 10 Creators Update.
  Fact 0.2: Windows Defender was first released as a free antispyware program download for Windows XP.
  Fact 0.3: Windows Defender shipped with Windows Vista.
  Fact 0.4: Windows Defender shipped with Windows 7.
  Fact 0.5: Windows Defender was made into a full antivirus program as part of Windows 8 and later versions.
  Fact 0.6: Windows Defender replaced Microsoft Security Essentials as part of Windows 8 and later versions.

Retrieved items:
<item 1>
Windows Defender
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 1>

<item 2>
Windows Defender
`` Windows Defender Beta 2 Review : Paul Thurrott 's SuperSite for Windows '' . SuperSite for Windows . Retrieved 26 November 2013 . Jump up ^ `` Windows
Defender : Startseite '' ( in German ) . Microsoft Corporation . Archived from the original on 30 January 2009 . Retrieved 8 May 2011 . Jump up ^ `` マイクロソフト
セキュリティ At Home '' ( in Japanese ) . Microsoft Corporation . Archived from the original on 18 January 2010 . Retrieved 8 May 2011 . Jump up ^ Thurrott , Paul (
24 October 2006 ) . `` Finally , Microsoft Ships Windows Defender '' . Windows IT Pro . Retrieved 8 May 2011 . Jump up ^ Thurrott , Paul ( 18 June 2009 ) . ``
Microsoft Security Essentials Public Beta '' . Paul Thurrott 's SuperSite for Windows . Retrieved 8 May 2011 . Jump up ^ Hau , Kevin ( 23 June 2009 ) .
</item 2>

<item 3>
Windows Defender
Windows Defender - wikipedia Windows Defender Jump to : navigation , search Not to be confused with Windows Defender Security Center . This article needs
additional citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and
removed . ( July 2009 ) ( Learn how and when to remove this template message ) Windows Defender A component of Microsoft Windows Windows Defender Antivirus , as
appears in the Windows 10 Creators Update Details Type Antivirus software on Windows 8 and later ; formerly spyware removal software Included with Windows Vista
and later , Windows Server 2016 Also available for Windows XP and Windows Server 2003 Support status Same as the version of Windows with which it is integrated
Related components Microsoft Security Essentials Windows Defender Security Center Windows Defender , officially called Windows Defender Antivirus in Windows 10
Creators Update , is an anti-malware component of Microsoft Windows.It was first released as a free antispyware program download for Windows XP , shipped with
Windows Vista and Windows 7 and made into a full antivirus program replacing Microsoft Security Essentials as part of Windows 8 and later versions .
</item 3>

<item 4>
Windows Defender
Since Windows 10 Anniversary Update , offline functionality is integrated into the regular Windows Defender program . Mitigated Security vulnerability ( edit )
On 5 May 2017 , Tavis Ormandy , a vulnerability researcher for Google , discovered a security vulnerability in the JavaScript analysis module ( NScript ) of
Microsoft Antimalware Engine ( MsMpEngine ) that impacted Windows Defender , Microsoft Security Essentials and System Center Endpoint Protection . By 8 May 2017
, Microsoft had released a patch to all affected systems . Ars Technica commended Microsoft for its unprecedented patching speed and said that the disaster had
been averted . See also ( edit ) Security and safety features new to Windows Vista References ( edit ) Jump up ^ `` Windows Defender '' . Download Center .
Microsoft . 23 May 2007 . Archived from the original on 29 April 2012 . ^ Jump up to : `` What is Windows Defender ? '' . Computer Hope . Retrieved 31 December
2017 . Jump up ^ Shultz , Greg . `` Windows Defender : Past , present , and future '' . Retrieved 13 June 2017 .
</item 4>

<item 5>
Windows Defender
Resource Manager Hyper - V Server Core Architecture Architecture of Windows NT Startup process NT Vista CSRSS Desktop Window Manager Portable Executable EXE DLL
Enhanced Write Filter Graphics Device Interface hal. dll I / O request packet Imaging Format Kernel Transaction Manager Library files Logical Disk Manager LSASS
MinWin NTLDR Ntoskrnl. exe Object Manager Open XML Paper Specification Registry Resource Protection Security Account Manager Server Message Block Shadow Copy
SMSS System Idle Process USER WHEA Win32 console Winlogon WinUSB Security Security and Maintenance BitLocker Data Execution Prevention Family Safety Kernel
Patch Protection Mandatory Integrity Control Protected Media Path User Account Control User Interface Privilege Isolation Windows Defender Windows Firewall
Compatibility COMMAND.COM Virtual DOS machine Windows on Windows WoW64 Windows Subsystem for Linux API Active Scripting WSH VBScript JScript COM ActiveX ActiveX
Document COM Structured storage DCOM OLE OLE Automation Transaction Server DirectX .
</item 5>

<item 6>
Windows Defender
Penton . Retrieved May 9 , 2015 . Jump up ^ `` Error message when you start a Windows Vista - based computer : ' Windows has blocked some startup programs ' ''
. Support . Microsoft . September 23 , 2011 . Archived from the original on April 7 , 2015 . Retrieved April 26 , 2017 . Jump up ^ Microsoft Standalone System
Sweeper Jump up ^ `` Windows Defender Offline '' . Microsoft.com . Microsoft . Retrieved 1 January 2012 . Jump up ^ `` Help protect my PC with Windows Defender
Offline '' Microsoft . Accessed 4 October 2016 Jump up ^ Anthony , Sebastian ( 9 May 2017 ) . `` Massive vulnerability in Windows Defender leaves most Windows
PCs vulnerable '' . Ars Technica . Condé Nast . Jump up ^ `` Microsoft Security Advisory 4022344 '' . TechNet . Microsoft . 8 May 2017 . External links ( edit )
Microsoft Security Portal ( hide ) Microsoft security products Numbers in brackets are the years of the initial release of the product . For Windows Windows
Firewall ( 2001 ) Baseline
</item 6>

<item 7>
Windows Defender
General availability ( edit ) On October 24 , 2006 , Microsoft released Windows Defender . It supports Windows XP and Windows Server 2003 ; however , unlike the
betas , it does not run on Windows 2000 . Conversion to antivirus ( edit ) Windows Defender was released with Windows Vista and Windows 7 , serving as their
built - in antispyware component . In Windows Vista and Windows 7 , Windows Defender was superseded by Microsoft Security Essentials , an antivirus product from
Microsoft which provided protection against a wider range of malware . Upon installation , Microsoft Security Essentials disabled and replaced Windows Defender
. In Windows 8 , Microsoft upgraded Windows Defender into an antivirus program very similar to Microsoft Security Essentials for Windows 7 and using the same
virus definition updates . MSE itself does not run on Windows versions beyond 7 . In Windows 8 and Windows 10 , Windows Defender is on by default . It switches
itself off upon installation of a third party anti-virus package . Starting with Windows 10 , Microsoft began to transfer the control of Windows Defender out of
its native client . Initially , its `` Settings '' dialog box was replaced by dedicated page in the Settings app .
</item 7>

<item 8>
Windows Defender
The first and last categories carry a link to learn more about the particular item , and the second category invites users to submit the program to Microsoft
SpyNet for analysis by community members . The Software Explorer feature has been removed from Windows Defender in Windows 7 . Notification of startup programs
that run as an administrator Windows Defender in Windows Vista automatically blocks all startup items that require administrator privileges to run ( this is
considered suspicious behavior for a startup item ) . This automatic blocking is related to the User Account Control functionality in Windows Vista , and
requires users to manually run each of these startup items each time they log in if they desire the item to run at startup . User interface In Windows Vista ,
it is possible to close the window and have the program run in the system tray while a scan is running . However , in Windows 7 , this functionality was removed
and the window must remain open while a scan is running . Windows Defender offline ( edit ) Windows Defender Offline ( formerly known as Standalone System
Sweeper Beta ) is a bootable standalone antimalware program that runs from a bootable disk and is designed to scan infected systems while their operating
systems are offline .
</item 8>

<item 9>
Windows Defender
For Windows Windows Firewall ( 2001 ) Baseline Security Analyzer ( 2004 ) Malicious Software Removal Tool ( 2005 ) Windows Defender ( 2006 ) Microsoft
SmartScreen ( 2006 ) Microsoft Security Essentials ( 2009 ) Microsoft Safety Scanner ( 2011 ) For Windows Server Exchange Online Protection ( 2007 ) System
Center Data Protection Manager ( 2007 ) Identity Manager ( 2010 ) Discontinued MSAV ( 1993 ) Threat Management Gateway ( 1997 ) OneCare Safety Scanner ( 2006 )
Unified Access Gateway ( 2007 ) Windows Live OneCare ( 2006 ) RootkitRevealer ( 2006 ) Related topics Data Execution Prevention Kernel Patch Protection
Mandatory Integrity Control MS Antivirus ( malware ) User Account Control Computer security portal Microsoft portal Software portal Microsoft Windows components
Management tools App Installer Command Prompt Control Panel Applets Device Manager Disk Cleanup Disk Defragmenter Driver Verifier Event Viewer IExpress
Management Console Netsh Performance Monitor Recovery Console Resource Monitor Settings Sysprep System Configuration System File Checker System Information
System Policy Editor System Restore Task Manager Windows Error Reporting Windows Ink Windows Installer PowerShell Windows Update Windows Insider WinRE WMI Apps
Alarms & Clock Calculator Calendar Camera Character Map Cortana Edge
</item 9>

<item 10>
Windows Defender
Retrieved 13 June 2017 . Jump up ^ `` How to Remove an Active - X Control in Windows '' . Microsoft . Retrieved 31 December 2017 . Jump up ^
http://www.windowscentral.com/whats-new-windows-defender-windows-10-anniversary-update ^ Jump up to : Thurrot , Paul ( 6 October 2010 ) . `` Microsoft Windows
Anti-Spyware Preview : Paul Thurott 's SuperSite for Windows '' . SuperSite for Windows . Retrieved 26 November 2013 . Jump up ^ `` Microsoft Acquires
Anti-Spyware Leader GIANT Company '' . PressPass . Microsoft . December 16 , 2004 . Retrieved 11 November 2009 . Jump up ^ `` Gates Highlights Progress on
Security , Outlines Next Steps for Continued Innovation '' . PressPass . Microsoft Corporation . February 15 , 2005 . Retrieved 11 November 2009 . Jump up ^
Thurrott , Paul ( 14 February 2006 ) . `` Windows Defender Beta 2 Review : Paul Thurrott 's SuperSite for Windows '' .
</item 10>

<item 11>
Windows Defender
Jump up ^ Hau , Kevin ( 23 June 2009 ) . `` Windows Defender and Microsoft Security Essentials '' . Microsoft Answers . Microsoft Corporation . Retrieved 8 May
2011 . Jump up ^ Marius , Marius Oiaga ( 30 August 2010 ) . `` Microsoft Security Essentials 1.0 and 2.0 Disable Windows Defender '' . Softpedia . SoftNews NET
SRL . Retrieved 8 May 2011 . Jump up ^ Windows 8 Consumer Preview : Set Up Windows 8 with the Web Installer Jump up ^ `` Protect your PC '' . Support ( 12 ed .
) . Microsoft . 8 September 2016 . Retrieved 14 December 2016 . Jump up ^ Lich , Brian ( 18 May 2017 ) . `` Windows Defender Antivirus in the Windows Defender
Security Center app '' . docs.microsoft.com . Microsoft . Jump up ^ Popa , Bogdan ( 24 August 2017 ) . `` Quick Tip : Use the Old Windows Defender in Windows 10
Creators Update '' . Softpedia . SoftNews .
</item 11>

<item 12>
Windows Defender
Security agents Security agents monitor the computer for malicious activities . Auto Start -- Monitors lists of programs that are allowed to automatically run
when the user starts the computer System Configuration ( settings ) -- Monitors security - related settings in Windows Internet Explorer Add - ons -- Monitors
programs that automatically run when the user starts Internet Explorer Internet Explorer Configurations ( settings ) -- Monitors browser security settings
Internet Explorer Downloads -- Monitors files and programs that are designed to work with Internet Explorer Services and Drivers -- Monitors services and
drivers as they interact with Windows and programs Application Execution -- Monitors when programs start and any operations they perform while running
Application Registration -- Monitors tools and files in the operating system where programs can register to run at any time Windows Add - ons -- Monitors add -
on programs for Windows Software Explorer The Advanced Tools section allows users to discover potential vulnerabilities with a series of Software Explorers .
They provide views of startup programs , currently running software , network connected applications , and Winsock providers ( Winsock LSPs ) . In each Explorer
, every element is rated as either `` Known '' , `` Unknown '' or `` Potentially Unwanted '' .
</item 12>

<item 13>
Windows Defender
Update Windows Insider WinRE WMI Apps Alarms & Clock Calculator Calendar Camera Character Map Cortana Edge Fax and Scan Feedback Hub Get Help Groove Music
Magnifier Mail Messaging Maps Media Player Movies & TV Mobility Center Money News Narrator Notepad OneDrive OneNote Paint Paint 3D People Phone Companion Photos
Quick Assist Snipping Tool Speech Recognition Skype Sports Sticky Notes View 3D Store Tips Voice Recorder Wallet Weather Windows To Go Windows Story Remix
WordPad Xbox Shell Action Center Aero AutoPlay AutoRun ClearType Explorer Search Indexing Service IFilter Saved search Namespace Special folder Start menu
Taskbar Task View Windows Spotlight Windows XP visual styles Services Service Control Manager BITS CLFS Multimedia Class Scheduler Shadow Copy Task Scheduler
Error Reporting Wireless Zero Configuration File systems CDFS DFS exFAT IFS FAT NTFS Hard link Junction point Mount Point Reparse point Symbolic link TxF EFS
ReFS UDF Server Domains Active Directory DNS Group Policy Roaming user profiles Folder redirection Distributed Transaction Coordinator MSMQ Windows Media
Services Rights Management Services IIS Remote Desktop Services WSUS SharePoint Network Access Protection PWS DFS Replication Remote Differential Compression
Print Services for UNIX Remote Installation Services Windows Deployment Services System Resource Manager Hyper - V Server Core Architecture Architecture of
Windows NT Startup process NT Vista CSRSS Desktop Window
</item 13>

<item 14>
Windows Defender
The same update introduced a new flat logo . History ( edit ) Beta ( edit ) Microsoft AntiSpyware Beta 1 ( Version 1.0. 701 ) Windows Defender is based on GIANT
AntiSpyware , which was originally developed by GIANT Company Software , Inc . The company 's acquisition was announced by Microsoft on December 16 , 2004 .
While the original GIANT AntiSpyware supported older Windows versions , support for the Windows 9x line of operating systems was later dropped . The first beta
version of Microsoft AntiSpyware was released on January 6 , 2005 and was basically a repackaged GIANT AntiSpyware . More builds were released in 2005 , with
the last Beta 1 refresh released on November 21 , 2005 . At the 2005 RSA Security conference , Chief Software Architect and co-founder of Microsoft , Bill Gates
, announced that Windows Defender ( which was known as Microsoft AntiSpyware prior to November 4 , 2005 ) would be made available free of charge to all validly
licensed Windows 2000 , Windows XP , and Windows Server 2003 users to help secure their systems against the increasing malware threat .
</item 14>

<item 15>
Windows Defender
Contents ( hide ) 1 Basic features 2 History 2.1 Beta 2.2 General availability 2.3 Conversion to antivirus 3 Advanced features 4 Windows Vista - specific
functionality 5 Windows Defender Offline 6 Mitigated security vulnerability 7 See also 8 References 9 External links Basic features ( edit ) Before Windows 8 ,
Windows Defender protected against spyware . It included a number of real - time security agents that monitored several common areas of Windows for changes
which might have been caused by spyware . It also included the ability to easily remove installed ActiveX software. Windows Defender featured integrated support
for Microsoft SpyNet that allows users to report to Microsoft what they consider to be spyware , and what applications and device drivers they allow to be
installed on their system . Protection against viruses was added in Windows 8 ; Windows Defender in Windows 8 resembles Microsoft Security Essentials ( MSE )
and uses the same virus definitions . In Windows 10 , Windows Defender settings are controlled by the Settings app , and the Settings button opens the Settings
app . In the Windows 10 Anniversary Update , toast notifications appear to announce the results of a scan , even if no viruses are found .
</item 15>

<item 16>
Windows Defender
Windows Defender ( Beta 2 ) was released on February 13 , 2006 . It featured the program 's new name and a significant user interface redesign . The core engine
was rewritten in C++ , unlike the original GIANT - developed one , which was written in Visual Basic . This improved the application 's performance . Also ,
since beta 2 , the program works as a Windows service , unlike earlier releases , which enables the application to protect the computer even when a user is not
logged on . Beta 2 also requires Windows Genuine Advantage validation . However , Windows Defender ( Beta 2 ) did not contain some of the tools found in
Microsoft AntiSpyware ( Beta 1 ) ; Microsoft removed the System Inoculation , Secure Shredder and System Explorer tools found in MSAS ( Beta 1 ) as well as the
Tracks Eraser tool , which allowed users to easily delete many different types of temporary files related to Internet Explorer 6 , including HTTP cookies , web
cache , and Windows Media Player playback history . Microsoft later released German and Japanese versions of Windows Defender ( Beta 2 ) . General availability
( edit ) On October 24 , 2006 , Microsoft released Windows Defender .
</item 16>

<item 17>
Windows Defender
Initially , its `` Settings '' dialog box was replaced by dedicated page in the Settings app . In Windows 10 Creators Update , Windows Defender is renamed
Windows Defender Antivirus to distinguish it from Windows Defender Security Center . The latter has become the default avenue to interface with Windows Defender
. While there is no shortcut on the Start menu for Windows Defender 's native client , it can still run . Advanced features ( edit ) Windows Defender
successfully blocks the EICAR test file Real - time protection In the Windows Defender options , the user can configure real - time protection options . Browser
integration Integration with Internet Explorer and Microsoft Edge enables files to be scanned as they are downloaded to detect malicious software inadvertently
downloaded . Although it does not integrate with non-Microsoft web browsers , Windows Defender scans for malicious downloaded files as part of its real - time
protection . Windows 10 's Anniversary Update introduced Limited Periodic Scanning , which optionally allows Windows Defender to scan a system periodically if
another antivirus app is installed . It also introduced Block at First Sight , which uses machine learning to predict whether a file is malicious . Windows
Vista - specific functionality ( edit ) Windows Defender had additional functionality in Windows Vista which was removed in subsequent versions of Windows .
</item 17>

<item 18>
Windows Defender
wikipedia.org/w/index.php?title=Windows_Defender&oldid=818651625 '' Categories : Microsoft software Microsoft Windows security technology Windows - only
freeware Spyware removal Windows components 2006 software Windows security software Hidden categories : CS1 German - language sources ( de ) CS1 Japanese -
language sources ( ja ) Articles needing additional references from July 2009 All articles needing additional references Talk Search Contents About Wikipedia
Čeština Dansk Deutsch Ελληνικά Español فارسی Français 한국어 Bahasa Indonesia Italiano עברית Bahasa Melayu Nederlands 日本 語 Norsk Polski Português Română Русский
සිංහල Simple English Suomi Svenska Tagalog தமிழ் ไทย Türkçe Українська Tiếng Việt 中文 Edit links This page was last edited on 4 January 2018 , at 20 : 09 . Text
is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 18>

<item 19>
Windows Defender
NET Framework Universal Windows Platform Windows Mixed Reality Windows Runtime WinUSB Games Solitaire Collection Discontinued Games 3D Pinball Chess Titans
FreeCell Hearts InkBall Hold ' Em Purble Place Reversi Spider Solitaire Solitaire Tinker Apps ActiveMovie Anytime Upgrade Address Book Backup and Restore
Cardfile CardSpace Contacts Desktop Gadgets Diagnostics DriveSpace DVD Maker Easy Transfer Fax File Manager Food & Drink Help and Support Center Health &
Fitness HyperTerminal Internet Explorer Journal Media Center Meeting Space Messaging Messenger Mobile Device Center Movie Maker MSN Dial - up NetMeeting
NTBackup Outlook Express Travel Photo Gallery Photo Viewer Program Manager Steps Recorder WinHelp Write Others ScanDisk File Protection Media Control Interface
Next - Generation Secure Computing Base POSIX subsystem Interix Video for Windows Windows SideShow Windows Services for UNIX Windows System Assessment Tool
WinFS Spun off to Microsoft Store DVD Player Hover ! Mahjong Minesweeper Antivirus software Companies Major Agnitum Avast Software AVG Technologies Avira
Bitdefender Comodo Dr.
</item 19>

<item 20>
Windows Defender
Softpedia . SoftNews . Jump up ^ Williams , Wayne ( 24 August 2017 ) . `` How to get the classic Windows Defender back on Windows 10 Creators Update '' .
BetaNews . Jump up ^ http://www.windowscentral.com/whats-new-windows-defender-windows-10-anniversary-update Jump up ^
http://betanews.com/2016/11/18/windows-10-block-at-first-sight-protection-in-windows-defender/ Jump up ^ `` Using Software Explorer in Windows Defender '' .
Support . Microsoft . Archived from the original on October 14 , 2009 . Retrieved April 26 , 2017 . Jump up ^ O'Reilly , Dennis ( April 22 , 2008 ) . ``
Software Explorer keeps unneeded apps from auto - starting '' . CNET . CBS Interactive . Retrieved May 9 , 2015 . Jump up ^ Thurrott , Paul ( October 6 , 2010 )
. `` Windows 7 Annoyances '' . Supersite for Windows . Penton . Retrieved May 9 , 2015 .
</item 20>
=== END ITEM id=aa84ae92fc904852 ===

=== ITEM id=e76f8bf70d12921f ===
Gold sentences and facts:
Sentence 0: The Eastern Coastal Plains refers to a wide stretch of landmass of India , lying between the Eastern Ghats and the Bay of Bengal . It is wider and leveled than the western coastal plains and stretches from Tamil Nadu in the south to West Bengal in the north through Andhra Pradesh and Odisha . Chilka Lake is a brackish water lake along the eastern coastal plain . It lies in the state of Odisha and stretches to the south of the Mahanadi Delta .
  Fact 0.0: The Eastern Coastal Plains refers to a wide stretch of landmass of India.
  Fact 0.1: The Eastern Coastal Plains lie between the Eastern Ghats and the Bay of Bengal.
  Fact 0.2: The Eastern Coastal Plains are wider and more leveled than the western coastal plains.
  Fact 0.3: The Eastern Coastal Plains stretch from Tamil Nadu in the south to West Bengal in the north.
  Fact 0.4: The Eastern Coastal Plains stretch through Andhra Pradesh and Odisha.
  Fact 0.5: Chilka Lake is a brackish water lake along the eastern coastal plain.
  Fact 0.6: Chilka Lake lies in the state of Odisha.
  Fact 0.7: Chilka Lake stretches to the south of the Mahanadi Delta.
Sentence 1: It is locally known as Utkal Plains in the Northern part between Cossye and Rushikulya Rivers , Northern Circars in the Central part between Rushikulya and Krishna Rivers and , as Coromandel Coast in the Southern part from the south of river Krishna till the Southern tip of Mainland India at Cape Comorin where it merges with the Western Coastal Plains .
  Fact 1.0: The Eastern Coastal Plains are locally known as Utkal Plains in the northern part between the Cossye and Rushikulya Rivers.
  Fact 1.1: The Eastern Coastal Plains are known as Northern Circars in the central part between the Rushikulya and Krishna Rivers.
  Fact 1.2: The Eastern Coastal Plains are known as Coromandel Coast in the southern part from the south of the river Krishna to the southern tip of mainland India at Cape Comorin.
  Fact 1.3: The Coromandel Coast merges with the Western Coastal Plains at Cape Comorin.

Retrieved items:
<item 1>
Economy of India
India receives an average annual rainfall of 1,208 millimetres ( 47.6 in ) and a total annual precipitation of 4000 billion cubic metres , with the total
utilisable water resources , including surface and groundwater , amounting to 1123 billion cubic metres . 546,820 square kilometres ( 211,130 sq mi ) of the
land area , or about 39 % of the total cultivated area , is irrigated . India 's inland water resources and marine resources provide employment to nearly six
million people in the fisheries sector . In 2010 , India had the world 's sixth - largest fishing industry . Amul Dairy Plant at Anand was a highly successful
co-operative started during the green revolution in the 1960s India exports more than 100,000 tonnes of processed cashew kernels every year . There are more
than 600 cashew processing units in Kollam alone . India is the largest producer of milk , jute and pulses , and has the world 's second - largest cattle
population with 170 million animals in 2011 .
</item 1>

<item 2>
Eastern coastal plains
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 2>

<item 3>
Agriculture in India
Of these , the groundwater system is the largest . Of the 160 million hectares of cultivated land in India , about 39 million hectare can be irrigated by
groundwater wells and an additional 22 million hectares by irrigation canals . In 2010 , only about 35 % of agricultural land in India was reliably irrigated .
About 2 / 3rd cultivated land in India is dependent on monsoons . The improvements in irrigation infrastructure in the last 50 years have helped India improve
food security , reduce dependence on monsoons , improve agricultural productivity and create rural job opportunities . Dams used for irrigation projects have
helped provide drinking water to a growing rural population , control flood and prevent drought - related damage to agriculture . Output ( edit ) Indian
agriculture is diverse , ranging from impoverished farm villages to developed farms using modern agricultural technologies . This image shows a farming
community in a more prosperous part of India . The changing face of Indian agriculture : formation of larger farms and adoption of wind power generation
technologies . A panoramic view of a rice , cassava and banana farm in Kerala state . A mustard farm in Rajasthan state . Amul : an integrated dairy with milk
processing plant in Gujarat state .
</item 3>

<item 4>
India’s Eastern Coastal Plains lie between the Eastern Ghats and Bay of Bengal, from Tamil Nadu to West Bengal. About 100–130 km wide, they include the Utkal
Plains, Northern Circars and Coromandel Coast. The Mahanadi, Godavari, Krishna and Kaveri form major deltas; rainfall comes from both monsoons, and Odisha’s
Chilika Lake is a brackish lagoon.

Since independence, Indian place names have changed through local
</item 4>

<item 5>
Dead Sea
Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu
Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley
Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic
plains moist deciduous forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau
Coromandel Coast Konkan False Divi Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay
of Bengal Gulf of Khambhat Gulf of Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman
Islands Nicobar Islands Maldive Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater
</item 5>

<item 6>
Geography of Nigeria
Plains rise to the north of the valleys . To the southwest of the Niger there is `` rugged '' highland , and to the southeast of the Benue hills and mountains
are found all the way to the border with Cameroon . Coastal plains are found in both the southwest and the southeast . Niger Delta ( edit ) This section needs
expansion . You can help by adding to it . ( January 2011 ) The Niger Delta is located in the southern part of Nigeria . It is one of the world 's largest
arcuate fan - shaped river deltas . The riverine area of the Niger Delta is a coastal belt of swamps bordering the Atlantic ocean . The swamps are vegetated
tidal flats formed by a reticulate pattern of interconnected meandering creeks and distributaries of the River Niger . Vegetation of the Niger Delta ( edit )
The vegetation of the Niger Delta consist mainly of forest swamps . The forest are of two types , nearest the sea is a belt of saline / brackish Mangrove swamp
separated from the sea by sand beach ridges within the mangrove swamp . Numerous sandy islands occur with fresh water vegetation .
</item 6>

<item 7>
Agriculture in India
Bhumivargaha , an Indian Sanskrit text , suggested to be 2500 years old , classifies agricultural land into 12 categories : urvara ( fertile ) , ushara ( barren
) , maru ( desert ) , aprahata ( fallow ) , shadvala ( grassy ) , pankikala ( muddy ) , jalaprayah ( watery ) , kachchaha ( contiguous to water ) , sharkara (
full of pebbles and pieces of limestone ) , sharkaravati ( sandy ) , nadimatruka ( watered from a river ) , and devamatruka ( rainfed ) . Some archaeologists
believe that rice was a domesticated crop along the banks of the river Ganges in the sixth millennium BC . So were species of winter cereals ( barley , oats ,
and wheat ) and legumes ( lentil and chickpea ) grown in northwest India before the sixth millennium BC .
</item 7>

<item 8>
Ring of Fire
Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant Southern Levant Transjordan Jordan Rift Valley Levantine Sea Golan Heights Hula Valley
Gaza Strip West Bank Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria
Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland
Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats
Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus
Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous
forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False
Divi Point Hindi Belt Ladakh Aksai Chin
</item 8>

<item 9>
Ancient Indian agriculture included a Sanskrit classification of 12 land types, from fertile and barren to river-watered and rainfed. Rice may have been
domesticated near the Ganges by the sixth millennium BC; northwest India cultivated cereals and legumes even earlier. Evidence from 12 southern sites shows
diverse crops, including pulses, millets, wheat, barley, cotton and linseed. Some accounts trace agriculture to 9000 BC, followed by settled life and improved
tools. Double monso
</item 9>

<item 10>
India receives 1,208 mm of annual rainfall and has 1,123 billion cubic metres of usable water; about 39% of cultivated land is irrigated. Fisheries employ
nearly six million people, and India ranked sixth globally in fishing in 2010. India leads in milk, jute and pulses, and ranks second in rice, wheat, sugarcane,
cotton, groundnuts, fruit, vegetables and silk. It is a major cashew exporter, with over 600 processing units
</item 10>

<item 11>
Sub-Saharan Africa
Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous forests
Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False Divi
Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay of Bengal Gulf of Khambhat Gulf of
Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman Islands Nicobar Islands Maldive
Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater Sunda Islands Lesser Sunda Islands
Indonesian Archipelago Timor New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula Gazelle Peninsula Philippine
Archipelago Luzon Visayas Mindanao Leyte Gulf Gulf of Thailand East Indies Nanyang Alpide belt Asia - Pacific Tropical Asia Ring of Fire Regions of Europe North
Nordic Northwestern Scandinavia Scandinavian Peninsula
</item 11>

<item 12>
India’s Eastern Coastal Plains stretch from Tamil Nadu to West Bengal, with major river deltas and Chilika Lagoon. Agriculture remains vital despite its
declining GDP share: it employs roughly half the workforce, supports major exports, and ranks among the world’s largest producers of crops, milk, and fish. The
Green Revolution achieved food self-sufficiency, while horticulture and fisheries expanded. However, yields remain below potential, and small farms, monsoon
dependence, weak irrigation, infrastructure, storage,
</item 12>

<item 13>
Agriculture in India
Crop yields vary significantly between Indian states . Some states produce two to three times more grain per acre than others . The table compares the statewide
average yields for a few major agricultural crops in India , for 2001 - 2002 . Crop Average farm yield in Bihar Average farm yield in Karnataka Average farm
yield in Punjab kilogram per hectare kilogram per hectare kilogram per hectare Wheat 2020 unknown 3880 Rice 1370 2380 3130 Pulses 610 470 820 Oil seeds 620 680
1200 Sugarcane 45510 79560 65300 Crop yields for some farms in India are within 90 % of the best achieved yields by farms in developed countries such as the
United States and in European Union . No single state of India is best in every crop . Tamil Nadu achieved highest yields in rice and sugarcane , Haryana in
wheat and coarse grains , Karnataka in cotton , Bihar in pulses , while other states do well in horticulture , aquaculture , flower and fruit plantations .
These differences in agricultural productivity are a function of local infrastructure , soil quality , micro-climates , local resources , farmer knowledge and
innovations .
</item 13>

<item 14>
Eastern coastal plains
pp. 20 -- 21 . ISBN 8171725163 . Geography of India Climate Climate Climatic regions Geology Fossil Parks Geology of India Indian Plate Stones Landforms Beaches
Canals Desert Extreme points Glaciers Islands Lakes Mountains Rivers Valleys Volcanoes Waterfalls Plains Indo - Gangetic Eastern Coastal Western Coastal Regions
North India Northeast India East India South India West India Central India Subdivisions Autonomous administrative divisions States and territories Districts
Cities Towns Municipalities Environment Biogeographic classification Ecoregions Fauna Flora Forests Issues Protected Areas Wildlife This Indian location article
is a stub . You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Eastern_coastal_plains&oldid=812520937 ''
Categories : Plains of India Coasts of India India geography stubs Hidden categories : Articles needing additional references from May 2015 All articles needing
additional references India articles missing geocoordinate data All articles needing coordinates All stub articles Talk About Wikipedia हिन्दी Português தமிழ்
Edit links This page was last edited on 28 November 2017 , at 08 : 32 .
</item 14>

<item 15>
Economy of India
-- World Bank : India Country Overview 2013 A critical problem facing India 's economy is the sharp and growing regional variations among India 's different
states and territories in terms of poverty , availability of infrastructure and socio - economic development . Six low - income states -- Assam , Chhattisgarh ,
Nagaland , Madhya Pradesh , Odisha and Uttar Pradesh -- are home to more than one - third of India 's population . Severe disparities exist among states in
terms of income , literacy rates , life expectancy and living conditions . The five - year plans , especially in the pre-liberalisation era , attempted to
reduce regional disparities by encouraging industrial development in the interior regions and distributing industries across states . The results have been
discouraging as these measures increased inefficiency and hampered effective industrial growth . The more advanced states have been better placed to benefit
from liberalisation , with well - developed infrastructure and an educated and skilled workforce , which attract the manufacturing and service sectors .
Governments of less - advanced states have tried to reduce disparities by offering tax holidays and cheap land , and focused on sectors like tourism which can
develop faster than other sectors .
</item 15>

<item 16>
Eastern coastal plains
The width of the plains varies between 100 and 130 km ( 62 to 80 miles ) . It is locally known as Utkal Plains in the Northern part between Cossye and
Rushikulya Rivers , Northern Circars in the Central part between Rushikulya and Krishna Rivers and , as Coromandel Coast in the Southern part from the south of
river Krishna till the Southern tip of Mainland India at Cape Comorin where it merges with the Western Coastal Plains . See also ( edit ) Western Coastal Plains
References ( edit ) Jump up ^ Sr. Bimcy ; Sr. Sisily ; Charlotte . Bibliographic information . Scholar Publishing House . pp. 20 -- 21 . ISBN 8171725163 .
</item 16>

<item 17>
Between 3,000 and 6,000 years ago, Indian farmers cultivated diverse crops, including oilseeds, pulses, cotton, fruits, and fenugreek. They had also
domesticated cattle, buffaloes, sheep, goats, pigs, and horses thousands of years ago. Some scientists believe agriculture spread across the Indian peninsula
10,000–3,000 years ago, beyond the fertile northern plains.
</item 17>

<item 18>
Eastern coastal plains
Eastern coastal plains - Wikipedia Eastern coastal plains Jump to : navigation , search This article relies largely or entirely on a single source . Relevant
discussion may be found on the talk page . Please help improve this article by introducing citations to additional sources . ( May 2015 ) View of Fields at
Biccavolu , Eastern coastal plains , Andhra Pradesh The Eastern Coastal Plains refers to a wide stretch of landmass of India , lying between the Eastern Ghats
and the Bay of Bengal . It is wider and leveled than the western coastal plains and stretches from Tamil Nadu in the south to West Bengal in the north through
Andhra Pradesh and Odisha . Chilka Lake is a brackish water lake along the eastern coastal plain . It lies in the state of Odisha and stretches to the south of
the Mahanadi Delta . Deltas of many of India 's rivers form a major portion of these plains . The Mahanadi , Godavari , Kaveri and Krishna rivers drain these
plains . The region receives both the Northeast & Southwest monsoon rains with its annual rainfall averaging between 1,000 and 3,000 mm ( 39 and 118 in ) .
</item 18>

<item 19>
Economy of India
It is upgrading its infrastructure . As of May 2014 , India had completed over 22,600 kilometres ( 14,000 mi ) of 4 - or 6 - lane highways , connecting most of
its major manufacturing , commercial and cultural centres . India 's road infrastructure carries 60 % of freight and 87 % of passenger traffic . Indian Railways
is the fourth - largest rail network in the world , with a track length of 114,500 kilometres ( 71,100 mi ) and 7,172 stations . This government - owned - and -
operated railway network carried an average of 23 million passengers a day , and over a billion tonnes of freight in 2013 . India has a coastline of 7,500
kilometres ( 4,700 mi ) with 13 major ports and 60 operational non-major ports , which together handle 95 % of the country 's external trade by volume and 70 %
by value ( most of the remainder handled by air ) . Nhava Sheva , Mumbai is the largest public port , while Mundra is the largest private sea port .
</item 19>

<item 20>
Sub-Saharan Africa
Arabian Peninsula Najd Hejaz Tihamah Eastern Arabia South Arabia Hadhramaut Arabian Peninsula coastal fog desert Tigris -- Euphrates Mesopotamia Upper
Mesopotamia Lower Mesopotamia Sawad Nineveh plains Akkad ( region ) Babylonia Canaan Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant
Southern Levant Transjordan Jordan Rift Valley Israel Levantine Sea Golan Heights Hula Valley Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai
Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater
Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt
South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir
Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal
Plains Meghalaya subtropical forests MENASA Lower
</item 20>
=== END ITEM id=e76f8bf70d12921f ===
