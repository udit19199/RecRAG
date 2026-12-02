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

=== ITEM id=c9fa7e6a668cb5f5 ===
Gold sentences and facts:
Sentence 0: Fastbacks were a Seattle, Washington, punk rock band.
  Fact 0.0: Fastbacks were a punk rock band.
  Fact 0.1: Fastbacks were from Seattle, Washington.
Sentence 1: Local Natives (previously known as Cavil at Rest) is an American indie rock band based in Silver Lake, Los Angeles, California, United States.
  Fact 1.0: Local Natives is an American indie rock band.
  Fact 1.1: Local Natives was previously known as Cavil at Rest.
  Fact 1.2: Local Natives is based in Silver Lake, Los Angeles, California, United States.

Retrieved items:
<item 1>
I Was Totally Destroying It
I Was Totally Destroying It is a five-piece powerpop band from Chapel Hill, North Carolina, featuring current and former members of Saddle Creek band Sorry
About Dresden.

 After self-releasing and touring the country behind their first full-length album, the band signed with Portland-based indie label Greyday Records.

 Since forming in 2007, the band has toured much of the country, playing with artists such as Conor Oberst and the Mystic Valley Band, Motion City Soundtrack,
Cursive, Superchunk, Portastatic, Ryan Ferguson (formerly of No Knife), Dear and the Headlights, Margot & the Nuclear So and So's, Snowden, Billy Bragg,
Annuals, Joan Jett, The Actual, Ozma, Polvo, Birds of Avalon and Blankface.

 Their next full-length, Horror Vacui, was released by Greyday in October 2009, and was co-produced by Josh Cain of Motion City Soundtrack.
</item 1>

<item 2>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 2>

<item 3>
Hummingbird (Local Natives album)
Hummingbird is the second studio album by American indie rock band Local Natives, released on January 29, 2013 on Frenchkiss Records in the US, and on
Infectious Records in Europe.

 Produced by The National guitarist Aaron Dessner, the album was preceded by the singles, "Breakers" and "Heavy Feet."

 "Breakers" reached #12 on the Billboard Top 200.

 The song "Mt. Washington" was also featured in the 2015 video game "Life Is Strange".
</item 3>

<item 4>
Head Automatica
Head Automatica is an American rock band from Long Island, New York fronted by Daryl Palumbo (also of Glassjaw).
</item 4>

<item 5>
Glassjaw
Glassjaw is an American post-hardcore band from Long Island, New York.

 The band is fronted by vocalist Daryl Palumbo and guitarist Justin Beck.

 The band has been influential in the progression of the underground music scene in the eastern United States and United Kingdom and on the post-hardcore genre,
and are known for their intense live shows and frequent line-up changes.
</item 5>

<item 6>
Not Your Fault
"Not Your Fault" is a song by American alternative rock band Awolnation.

 It was originally written by frontman Aaron Bruno and recorded by the band for their debut studio album "Megalithic Symphony", where it appears as the twelfth
track.

 "Not Your Fault" was released to American modern rock radio on October 17, 2011, and was also released as a single in the United Kingdom and Bosnia on February
26, 2012.

 The single peaked at numbers three and eleven on the US "Billboard" Alternative Songs and Rock Songs charts, respectively.
</item 6>

<item 7>
Zac Farro
Zachary Wayne "Zac" Farro (born June 4, 1990) is an American musician and drummer of the rock band Paramore.

 He is also the younger brother of Josh Farro, who is Paramore's former lead guitarist and backing vocalist.

 After he and his brother exited Paramore in 2010, Josh formed a band named Novel American, which Zac was also a part of.

 Zac is currently the sole member of the band HalfNoise.

 Farro rejoined Paramore on February 2, 2017.
</item 7>

<item 8>
Native Tour
The Native Tour (also known as the Native Summer Tour in North America or Native Fall Tour in Europe) is the third headlining concert tour by American pop-rock
band, OneRepublic in support of their third studio album, "Native" (2013).

 OneRepublic were joined on the Native Summer leg of the tour by, The Script and American Authors, and on the European "Native Fall Tour" leg by Kongos.

 The tour has traveled across five continents; Asia, Europe, Oceania, North America, and Africa.

 The tour began on April 2, 2013, in Milan, Italy and finished on September 20, 2015, in São Paulo, Brazil.
</item 8>

<item 9>
The Shins
The Shins are an American indie rock band from Albuquerque, New Mexico, formed in 1996.

 The band's current lineup consists of James Mercer (vocals, guitar, songwriter), Jon Sortland (drums), Mark Watrous (guitar), Casey Foubert (guitar), Yuuki
Matthews (bass), and Patti King (keyboards).

 The band is based in Portland, Oregon.
</item 9>

<item 10>
The Lumineers
The Lumineers are an American folk rock/Americana band based in Denver, Colorado.

 The founding members are Wesley Schultz (lead vocals, guitar) and Jeremiah Fraites (drums, percussion).

 Schultz and Fraites began writing and performing together in Ramsey, New Jersey in 2005.

 Cellist and vocalist Neyla Pekarek joined the band in 2010.

 The Lumineers emerged as one of the most popular folk rock/Americana artists during the revival of those genres and their growing popularity in the 2010s.

 The band's stripped back raw sound draws heavily from artists that influenced Schultz and Fraites such as Bruce Springsteen, Bob Dylan and Tom Petty.

 They are known for their energetic live shows and several international hit singles including "Ho Hey”, “Stubborn Love”, “Ophelia” and “Cleopatra”.

 The band has become one of the top touring bands in the U.S. and also sells out shows around the world.
</item 10>

<item 11>
Back to the Beat (EP)
Back to the Beat was the first significant EP release by the Minneapolis based pop punk band Motion City Soundtrack.

 The EP was recorded in Sound In Motion Recordings and released by Modern Radio Records and includes tracks that were later re-released.

 "Throw Down", "Back to the Beat" and "Capital H" were re-released on a split EP with Schatzi.

 "Capital H" was re-released on Motion City Soundtrack's first album "I Am the Movie".

 At the time of recording, the band members differed from the Motion City Soundtrack line-up formed in 2002.

 They were Joshua Cain on guitar and vocals, Austin Lindstrom on bass guitar, Joel Habedank on drums and Justin Pierre on lead vocals, guitar and keyboard.
</item 11>

<item 12>
New Found Glory
New Found Glory (formerly A New Found Glory) is an American rock band from Coral Springs, Florida, formed in 1997.

 The band currently consists of Jordan Pundik (lead vocals), Ian Grushka (bass guitar), Chad Gilbert (lead guitar, backing vocals), and Cyrus Bolooki (drums).

 Longtime rhythm guitarist and lyricist Steve Klein departed from the band in late 2013, following "personal differences."

 During their lengthy recording career, the band have released nine studio albums, one live album, two EPs, and three cover albums.
</item 12>

<item 13>
Poco
Poco is an American country rock band originally formed by Richie Furay, Jim Messina and Rusty Young.

 Formed following the demise of Buffalo Springfield in 1968, Poco was part of the first wave of the West Coast country rock genre.

 The title of their first album, "Pickin' Up the Pieces", is a reference to the break-up of Buffalo Springfield.

 Throughout the years Poco has performed in various groupings, and is still active.
</item 13>

<item 14>
Fader Label
FADER Label is an independent record label based in New York City that has released albums by Matt and Kim, Yuna, Editors, Neon Indian, Birdmonster, and Saul
Williams.

 It was founded in 2002 by Rob Stone and Jon Cohen.
</item 14>

<item 15>
Fastbacks
Fastbacks were a Seattle, Washington, punk rock band.

 Formed in 1979 by songwriter/guitarist Kurt Bloch (born August 28, 1960), and friends Lulu Gargiulo (guitar and vocals, born October 12, 1960) and Kim Warnick
(bass and vocals, born April 7, 1959), they disbanded in 2001.

 Their sound mixed a generally punk rock approach to vocals and sound textures with poppy tunes and strong musicianship.
</item 15>

<item 16>
Yeah! (Fuel song)
"Yeah!"

 is the first song released from Fuel's album "Puppet Strings".

 It is also the first song released featuring original lead singer Brett Scallions since Fuel's 2003 studio album "Natural Selection".
</item 16>

<item 17>
Local Natives
Local Natives (previously known as Cavil at Rest) is an American indie rock band based in Silver Lake, Los Angeles, California, United States.

 Their debut album, "Gorilla Manor", was first released in the UK in November 2009, and later released in the US on February 16, 2010.

 The album received mostly positive reviews and debuted in the Billboard 200 and at No. 3 in the New Artist Chart.

 Their second album, "Hummingbird", was released in January 2013.

 Their third album, "Sunlit Youth", was released in September 2016.
</item 17>

<item 18>
From the Screen to Your Stereo
From the Screen to Your Stereo is an EP by A New Found Glory (now New Found Glory) released on 28 March 2000 by Drive-Thru Records.

 All the tracks are covers of songs from motion picture soundtracks.

 The album was pressed on 10" vinyl and released in three different colors: light marble blue, marble red, and white.

 The vinyl pressing featured a bonus track.

 In 2002, the album was released on a non-US split with the Japanese band Nicotine entitled Movie Addiction, where on this split, Nicotine also covered songs
from movies.

 In 2007 the band released a follow up, this time a full-length album titled "From the Screen to Your Stereo Part II".
</item 18>

<item 19>
OK Go
OK Go is an American rock band originally from Chicago, Illinois, now based in Los Angeles, California.

 The band is composed of Damian Kulash (lead vocals, guitar), Tim Nordwind (bass guitar and vocals), Dan Konopka (drums and percussion) and Andy Ross (guitar,
keyboards and vocals), who joined them in 2005, replacing Andy Duncan.

 The band is known for its often quirky and elaborate one-take music videos.
</item 19>

<item 20>
Clearview 77
Clearview 77 was a punk rock quartet hailing from Brooklyn, NY.

 Born in the summer of 1996, CV77 was the true definition of the "local" band.

 The band has played countless shows within the East Coast with acts like Face to Face, New Found Glory, Finch, Saves the Day, The Amazing Crowns, US Bombs, Big
Wig, Murphy's Law, Alkaline Trio, The Queers, GOB, and many more.

 In their 8-year existence the band managed to finish at the top of the charts and competitions for CMJ, Discmakers, Garageband.com, mp3.com, Jim Beam,
Loudenergy, had a song aired on CNN and Good Morning America, and added to college radio stations across the US.

 The band also finished in the top 10 in 92.3 FM K-ROCK' best unsigned band of 2000 contest.

 Clearview 77 have also been featured on multiple compilations with acts like NOFX, New Found Glory, Auto Pilot Off, Agnostic Front, Midtown, ALL, Saves the
Day, Down By Law, Circle Jerks, and many more.
</item 20>
=== END ITEM id=c9fa7e6a668cb5f5 ===

=== ITEM id=93c5092dc3ed2b9c ===
Gold sentences and facts:
Sentence 0: The ABA Model Rules of Professional Conduct , created by the American Bar Association ( ABA ) , are a set of rules that prescribe baseline standards of legal ethics and professional responsibility for lawyers in the United States . They were promulgated by the ABA House of Delegates upon the recommendation of the Kutak Commission in 1983 . The rules are merely recommendations , or models , ( hence the name `` Model Rules '' ) and are not themselves binding . However , having a common set of Model Rules facilitates a common discourse on legal ethics , and simplifies professional responsibility training as well as the day - to - day application of such rules . As of 2015 , 49 states and four territories have adopted the rules in whole or in part , of which the most recent to do so was the Commonwealth of the Northern Mariana Islands in March 2015 . California is the only state that has not adopted the ABA Model Rules , while Puerto Rico is the only U.S. jurisdiction outside of confederation has not adopted them but instead has its own Código de Ética Profesional .
  Fact 0.0: The ABA Model Rules of Professional Conduct were created by the American Bar Association (ABA).
  Fact 0.1: The ABA Model Rules of Professional Conduct are a set of rules.
  Fact 0.2: The ABA Model Rules prescribe baseline standards of legal ethics for lawyers in the United States.
  Fact 0.3: The ABA Model Rules prescribe baseline standards of professional responsibility for lawyers in the United States.
  Fact 0.4: The ABA House of Delegates promulgated the rules upon the recommendation of the Kutak Commission.
  Fact 0.5: The Kutak Commission's recommendation came in 1983.
  Fact 0.6: The rules are merely recommendations, or models.
  Fact 0.7: The name Model Rules reflects that the rules are recommendations or models.
  Fact 0.8: The rules are not themselves binding.
  Fact 0.9: Having a common set of Model Rules facilitates a common discourse on legal ethics.
  Fact 0.10: Having a common set of Model Rules simplifies professional responsibility training.
  Fact 0.11: Having a common set of Model Rules simplifies the day-to-day application of such rules.
  Fact 0.12: As of 2015, 49 states and four territories had adopted the rules in whole or in part.
  Fact 0.13: The most recent jurisdiction to adopt the rules as of 2015 was the Commonwealth of the Northern Mariana Islands.
  Fact 0.14: The Commonwealth of the Northern Mariana Islands adopted the rules in March 2015.
  Fact 0.15: California is the only state that has not adopted the ABA Model Rules.
  Fact 0.16: Puerto Rico is the only U.S. jurisdiction outside of confederation that has not adopted the ABA Model Rules.
  Fact 0.17: Puerto Rico has its own Codigo de Etica Profesional instead.

Retrieved items:
<item 1>
American Bar Association Model Rules of Professional Conduct
External links ( edit ) The ABA Model Rules of Professional Conduct Pre-2002 Changes to the Model Rules since its adoption in 1983 from Cornell Law School
Retrieved from `` https://en.wikipedia.org/w/index.php?title=American_Bar_Association_Model_Rules_of_Professional_Conduct&oldid=789593953 '' Categories : 1983
in law Legal ethics Codes of conduct American Bar Association United States law 1983 documents Hidden categories : Articles containing potentially dated
statements from 2015 All articles containing potentially dated statements Talk Contents About Wikipedia 한국어 Suomi Edit links This page was last edited on 8 July
2017 , at 08 : 30 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree
to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 1>

<item 2>
American Bar Association Model Rules of Professional Conduct
Another notable difference is that ABA Model Rule 1.8 ( j ) contains an outright ban on sexual relations between attorney and client ( unless the relationship
predated the legal representation ) , while California Rule 3 - 120 only prohibits sexual relationships , that Require or demand sexual relations with a client
incident to or as a condition of any professional representation ; or , 2 ) Employ coercion , intimidation , or undue influence in entering into sexual
relations with a client ; or , 3 ) Continue representation of a client with whom the member has sexual relations if such sexual relations cause the member to
perform legal services incompetently . The rule does not mention contracts for sexual services ( i.e. prostitution ) but as these contracts are criminally
illegal in California , it is arguably not necessary to specify them . A third major difference is that ABA Model Rule 4.1 prohibits an attorney from making a
`` false statement of material fact or law to a third person . '' While the ABA model expressly applies to any context in which a lawyer acts in a
representative capacity , California Rule 5 - 200 prohibits an attorney only from making false statements before a court .
</item 2>

<item 3>
American Bar Association Model Rules of Professional Conduct
In contrast to most Commonwealth countries , where transactional lawyers and litigators are separately licensed as `` solicitors '' and `` barristers , ''
respectively ; all American attorneys are licensed to practice as both solicitors and barristers ( therefore these terms are almost never used ) . Likewise ,
whereas solicitors in England and Wales are professionally self - regulated by the private - sector Law Society of England and Wales while barristers are self -
regulated by the private - sector General Council of the Bar , attorneys in all states except California , all territories and the District of Columbia are
generally regulated by the public sector judicial branch of state , district or territorial government , as officers of the court . The legal profession in
California is regulated jointly by the California Supreme Court , mostly through its agency the State Bar of California and by the California Legislature ,
which exercises legislative control over all professions . Within the public sector regulatory agencies , boards and organisations , officers are invariably
licensed members of the pertinent profession while key managerial and general staff typically are not . The Executive Director and Deputy Executive Director of
the State Bar of California , for example , are active members of the State Bar .
</item 3>

<item 4>
American Bar Association Model Rules of Professional Conduct
American Bar Association Model Rules of professional conduct - wikipedia American Bar Association Model Rules of professional conduct Jump to : navigation ,
search Professional responsibility Duties to the client Confidentiality Avoiding conflict of interest Due diligence and Competence ( law ) Avoid commingling
Avoid self - dealing Effective assistance Avoid fee splitting Withdrawal from representation Duties to the court Disclosure of perjury Disclosure of adverse
authority Duties to the profession Limitations on legal advertising Report misconduct Sources of law ABA Model Rules Penalties for misconduct Disbarment
Judicial misconduct The ABA Model Rules of Professional Conduct , created by the American Bar Association ( ABA ) , are a set of rules that prescribe baseline
standards of legal ethics and professional responsibility for lawyers in the United States . They were promulgated by the ABA House of Delegates upon the
recommendation of the Kutak Commission in 1983 . The rules are merely recommendations , or models , ( hence the name `` Model Rules '' ) and are not themselves
binding . However , having a common set of Model Rules facilitates a common discourse on legal ethics , and simplifies professional responsibility training as
well as the day - to - day application of such rules .
</item 4>

<item 5>
As of January 2017, 27 jurisdictions were listed as adopting the Uniform Bar Examination (UBE), with first administrations ranging from Missouri and North
Dakota in February 2011 to planned administrations in Maine (July 2017) and Massachusetts (January 2018). Connecticut, Oregon, South Carolina, and West Virginia
began in January 2017. The text then introduces the Multistate Bar Examination (MBE) but cuts off before describing it.
</item 5>

<item 6>
American Bar Association Model Rules of Professional Conduct
This is due to California law and public policy being so markedly different from the rest of the country in so many ways . For example , California is one of
only four states where covenants not to compete are void as against public policy ; and it is one of only three states where trusts are presumed to be revocable
unless the trust instrument explicitly states the trust is irrevocable ( whereas the opposite is true in the other 47 states ) . By way of comparative example ,
California has long held the position that clients must be encouraged to speak candidly to their legal counsel about both past and future actions knowing their
statements will be held in complete confidence . Their counsel can then explain the relevant law to them and urge them to conform their future conduct to the
law , thus promoting lawful conduct . In contrast , ABA Model Rule 1.6 contains exceptions to confidentiality for both violent and nonviolent ( e.g. financial )
future crimes , which California believes creates a strong disincentive for clients to discuss their future plans with their attorneys - but for which the
client might chose to comply with the law instead of violating it .
</item 6>

<item 7>
American Bar Association Model Rules of Professional Conduct
However , the Model Rules have been adopted , in whole or in part , and sometimes in variation , as the rules of professional conduct for attorneys in 49 states
, the District of Columbia , and four of the five inhabited U.S. territories . The rules of professional conduct or professional responsibility adopted in a
particular state are legally enforceable against the lawyers of that state as well as any lawyer practicing there on a pro hac vice basis . On December 17 ,
2008 , New York announced that it would finally abandon the old ABA Model Code of Professional Responsibility ( the last state to do so ) and adopt a heavily
modified version of the ABA Model Rules , effective April 1 , 2009 . New York 's version of the Model Rules was created by adjusting the standard Model Rules to
reflect indigenous New York rules that had been incorporated over the years into its version of the Model Code .
</item 7>

<item 8>
The ABA Model Rules of Professional Conduct, recommended by the Kutak Commission and adopted by the ABA House of Delegates in 1983, set baseline ethical
standards covering lawyers’ duties to clients, courts, and the profession. They are nonbinding models, but jurisdictions make adopted versions enforceable. By
2015, 49 states, D.C., and four territories had adopted them wholly or partly; California retained distinct rules, while Puerto Rico had its own code. State
variations include New
</item 8>

<item 9>
As of January 2017, several of the largest legal markets—California, Florida, Illinois and Texas—had not adopted the UBE. Concerns included its lack of
state-law questions and the increased influence it would give the NCBE over bar credentialing.
</item 9>

<item 10>
Directors owe fiduciary duties and must avoid engagements where personal interests conflict, or may conflict, with the company’s interests; fairness is not a
defense. Members may often ratify such transactions, and company constitutions may modify the rule. Many jurisdictions also require directors to disclose
interests in transactions, with fines possible for failing to do so. Directors may not use company property, opportunities, or information for personal profit
without the company’s informed consent.
</item 10>

<item 11>
Bar examination
2017 ) , South Dakota , Utah , Washington , West Virginia , Wisconsin , Wyoming . The MEE can cover any of the following areas : Business associations -- Agency
and partnership , corporations , limited liability companies Conflict of laws Constitutional law Contracts Criminal law and procedure Evidence Family law
Federal civil procedure Real property Torts Trusts and estates -- decedents ' estates ; trusts and future interests Uniform Commercial Code -- Article 3 ,
Negotiable Instruments ; Article 4 ( Bank Deposits and Collections ) ; Article 9 , Secured Transactions MEE questions are actually drafted by the NCBE Drafting
Committee , with the assistance of outside academics and practitioners who are experts in the fields being tested . After initial drafting , the questions are
pretested , analyzed by outside experts and a separate NCBE committee , reviewed by boards of bar examiners in the jurisdictions that use the test , and then
revised by the Drafting Committee in accordance with the results of this process . Each MEE question is accompanied by a grading guide , and the NCBE sponsors a
grading workshop on the weekend following the bar exam whose results are provided to bar examiners .
</item 11>

<item 12>
American Bar Association Model Rules of Professional Conduct
Jump up ^ http://www.mebaroverseers.org/attorney_regulation/maine_conduct_rules.html Jump up ^
http://www.maine.gov/tools/whatsnew/index.php?topic=mebar_overseers_bar_rules&id=88185&v=article Jump up ^ http://www.cnmilaw.org/pdf/court_rules/R07.pdf
Northern Mariana Islands Rules of Attorney Discipline and Procedure . ^ Jump up to : Rogers , Joan C. ( 2 October 2014 ) . `` California Justices Tell State Bar
to Redo Proposals for Updating Lawyer Conduct Rules '' . ABA / BNA Lawyers ' Manual on Professional Conduct . Bloomberg BNA . Retrieved 15 October 2014 . ^ Jump
up to : Zitrin , Richard ( 10 October 2014 ) . `` Viewpoint : State Supreme Court Resets Ethics Rewrite '' . The Recorder . ALM Media Properties , LLC .
Retrieved 15 October 2014 . Jump up ^ http://www.calbar.ca.gov/AboutUs/BoardofTrustees.aspx Board of Trustees , State Bar of California .
</item 12>

<item 13>
American Bar Association Model Rules of Professional Conduct
Another important factor is that the legal profession is regulated very differently in California than it is in the rest of the United States . Outside of
California , the profession is regulated solely by the judicial branch of state government . Within California , the State Bar of California operates as a state
government agency under the supervision of the California Supreme Court ; but the State Bar was created by the California Legislature , and the Legislature has
full power to regulate the legal profession , if it so wishes . In particular , the State Bar can not collect annual member dues unless and until the California
Legislature passes an annual State Bar Dues Bill , which the governor must sign into law . When Governor Pete Wilson vetoed the dues bill in 1997 , the State
Bar effectively shut down operations except for self - funded activities like the California Bar Exam . In 2010 , Governor Arnold Schwarzenegger vetoed the dues
bill but a crisis was averted on that occasion . But the most important reason the California Bar is reluctant to adopt the ABA Model Rules is that most members
believe the ABA Model Rules would not sufficiently protect the California public from harm .
</item 13>

<item 14>
American Bar Association Model Rules of Professional Conduct
California ( edit ) California still has its own set of unique rules governing professional attorney conduct . Although many of the rules are similar and
sometimes identical to the ABA Model Rules , the California rules differ markedly from the ABA models in both format , scope and content . For example , under
the ABA Model Rules , an attorney may be disciplined for the appearance of impropriety , regardless whether any actual impropriety occurred ; whereas the
California rules permit discipline for only actual impropriety . This reflects the nature of California law . It is unlikely that California will ever adopt the
ABA Model Rules apart beyond harmonising the format and existing California rules that are identical or nearly identical to ABA Model Rules . Reasons for this
reluctance include the fact there are more than 280,000 attorneys licensed in California , so a drastic change from the existing rules to completely different
rules would shock the profession and , ultimately , would most likely fail . Additionally , many of California 's rules of professional conduct are established
by statute and , thus , would require action by the California Legislature to change them ; or , alternatively , action by the people of California through the
voter initiative process .
</item 14>

<item 15>
American Bar Association Model Rules of Professional Conduct
As of 2015 , 49 states and four territories have adopted the rules in whole or in part , of which the most recent to do so was the Commonwealth of the Northern
Mariana Islands in March 2015 . California is the only state that has not adopted the ABA Model Rules , while Puerto Rico is the only U.S. jurisdiction outside
of confederation has not adopted them but instead has its own Código de Ética Profesional . Contents ( hide ) 1 State , commonwealth and territorial adoptions
of the Rules 1.1 California 2 Professional regulation 3 See also 4 References 5 External links State , Commonwealth and territorial adoptions of the Rules (
edit ) The American Bar Association is a private sector voluntary professional association . As such , it has no lawmaking power or regulatory authority , but
it is just like any other nongovernmental bar association . Accordingly , the Model Rules are not legally binding on ABA members or within any particular
jurisdiction .
</item 15>

<item 16>
Board of directors
( eds ) , Comparative Corporate Governance : The State of the Art and Emerging Research ( Clarendon 1998 ) KJ Hopt and PC Leyens , ' Board Models in Europe --
Recent Developments of Internal Corporate Governance Structures in Germany , the United Kingdom , France , and Italy ' ( 2004 ) EGCI Working Paper Robert ,
Henry M. ; et al. ( 2011 ) . Robert 's Rules of Order Newly Revised ( 11th ed . ) . Philadelphia , PA : Da Capo Press . ISBN 978 - 0 - 306 - 82020 - 5 .
Archived from the original on 26 July 2017 . External links ( edit ) Web site of the Board of a large U.S. university , illustrating a typical board 's
composition , duties , concerns , etc . Guidance on director 's duties ( Lemon & Co ) National Association of Corporate Directors European Directors and Board
Members Association Corporate Governance Board Leadership Training , Global Corporate Governance Forum BoardofDirectors.com.
</item 16>

<item 17>
Board of directors
Investopedia . Retrieved 24 May 2013 . Jump up ^ `` Executive Director '' . Business Dictionary . Retrieved 24 May 2013 . Jump up ^ Board Process Archived 20
February 2009 at the Wayback Machine . ^ Jump up to : `` Frequently Asked Questions about RONR ( Question 19 ) '' . The Official Robert 's Rules of Order Web
Site . The Robert 's Rules Association . Archived from the original on 26 July 2017 . Retrieved 24 December 2015 . Jump up ^ `` National Association of
Parliamentarians > > FAQ '' ... the 11th edition of Robert 's Rules of Order Newly Revised is the current edition of the most widely used reference for meeting
procedure and business rules in the English - speaking world . Jump up ^ Robert 2011 , p. 9 - 10,487 - 488 . Jump up ^ Robert III , Henry M. ; et al. ( 2011 ) .
Robert 's Rules of Order Newly Revised In Brief ( 2nd ed . ) . Philadelphia , PA : Da Capo Press . p.
</item 17>

<item 18>
American Bar Association Model Rules of Professional Conduct
Even though New York did not adopt the Model Rules verbatim , the advantage of adopting its overall structure is that it simplifies the professional
responsibility training of New York lawyers , and makes it easier for out - of - state lawyers to conform their conduct to New York rules by simply comparing
their home state 's version of the Model Rules to New York 's version . In June 2009 , the Supreme Court of Maine approved the adoption of the Model Rules in
that state , effective August 1 , 2009 . Among the portions of the Model Rules that the Maine Rules of Professional Conduct do not include is Model Rule 1.8 ( j
) ( 2002 ) categorically prohibiting sexual relations between lawyer and client . In March 2015 , the Supreme Court of the Commonwealth of the Northern Mariana
Islands adopted its current Rules of Attorney Discipline and Procedure , which incorporates the ABA Model Rules by reference and expands upon them by adding
another 22 local rules of professional conduct . California ( edit ) California still has its own set of unique rules governing professional attorney conduct .
</item 18>

<item 19>
American Bar Association Model Rules of Professional Conduct
In 2001 , the Commission for the Revision of the Rules of Professional Conduct of the State Bar of California began a comprehensive revision of the California
rules that would , among other things , convert them into a localized version of the ABA Model Rules . However , the Commission 's progress had been extremely
slow , simply because there are so many substantive and structural differences between the California rules and the ABA models . In October 2010 , the State Bar
of California formally adopted the Commission 's report , recommending adoption of 67 proposed changes to harmonise the California Rules of Professional Conduct
with the ABA Model Rules of Professional Responsibility . On September 19 , 2014 , however , for reasons that were not fully explained , the Supreme Court of
California rejected all of the proposed revisions and returned them to the State Bar . The Court 's letter directed the State Bar to start the process all over
again with a new Commission , and to submit a new set of revised rules by March 31 , 2017 . Professional regulation ( edit ) Except for the Patent Bar , there
is no national legal profession in the United States but there are 56 separate legal professions .
</item 19>

<item 20>
American Bar Association Model Rules of Professional Conduct
While either of their secretaries could be a member of the State Bar , they most likely are not . Similarly , the Board of Trustees that oversee the business
operations of the State Bar of California under supervision of the California Supreme Court is legally required to be a mix of attorneys licensed to practice in
California and `` public members '' who may not be licensed attorneys . So , while American attorneys are regulated by public sector agencies instead of private
sector law societies , most of the people who develop the regulatory policies are practising attorneys and sitting judges , so there is a degree of self -
regulation but not nearly to the same degree that solicitors and barristers in England and Wales , and other Commonwealth jurisdictions are self - regulated by
private sector associations . See also ( edit ) American Bar Association Model Code of Professional Responsibility American Bar Association References ( edit )
Jump up ^ Press Release : New Attorney Rules of Professional Conduct Announced , Communications Office of the New York Courts , 17 December 2008 .
</item 20>
=== END ITEM id=93c5092dc3ed2b9c ===

=== ITEM id=83cd1ad3350018db ===
Gold sentences and facts:
Sentence 0: In the United States , there is an Animal Welfare Act that was produced in 1966 . This law protects animals in acts of research , transportation , and sale . Generally , animals are protected from any torture , neglect , or killing . There have been many amendments made towards this act to keep it updated . In order to be charged for animal abuse , there has to be prosecution and a trial . While there is only one act covering the entire United States , there are more current laws surrounding animal rights , which vary by state . Even though there are policies and severe consequences , the laws are not normally enforced with as much force or timeliness as regular crime .
  Fact 0.0: In the United States, there is an Animal Welfare Act.
  Fact 0.1: The Animal Welfare Act was produced in 1966.
  Fact 0.2: The Animal Welfare Act protects animals in acts of research, transportation, and sale.
  Fact 0.3: Under the Animal Welfare Act, animals are generally protected from any torture, neglect, or killing.
  Fact 0.4: Many amendments have been made to the Animal Welfare Act to keep it updated.
  Fact 0.5: To be charged for animal abuse, there has to be prosecution and a trial.
  Fact 0.6: Only one act covers the entire United States.
  Fact 0.7: There are more current laws surrounding animal rights, and these laws vary by state.
  Fact 0.8: There are policies and severe consequences for animal abuse.
  Fact 0.9: Animal abuse laws are not normally enforced with as much force or timeliness as regular crime.

Retrieved items:
<item 1>
Animal rights movement
Other books regarded as important include philosopher Tom Regan 's The Case for Animal Rights ( 1983 ) ; Created from Animals : The Moral Implications of
Darwinism by James Rachels ( 1990 ) ; Animals , Property , and the Law ( 1995 ) by legal scholar Gary Francione , Rattling the Cage : Toward Legal Rights for
Animals by another legal scholar Steven M. Wise ( 2000 ) ; and Animal Rights and Moral Philosophy by Julian H. Franklin ( 2005 ) . Gender , class , and other
factors ( edit ) The movement predominately comprises upper - class and middle - class white female members , owing this to its associations with the Victorian
English animal protection movement and American feminism and environmentalism movements . As such , the movement is widely associated in public spheres with
women , femininity , and effeminacy . Public perception of the movement is influenced by gendered evaluations ; movement outsiders tend to view activists as
irrational by virtue of overly emotional sentiments . Aware of this , activists have strategically incorporated men into positions of leadership and theory
production , in order to legitimate the movement and counter popular beliefs about the primacy of emotion in the animal rights movement .
</item 1>

<item 2>
Animal rights movement
Some arson , property destruction and vandalism has been linked to various animal rights groups Activists who have carried out or threatened acts of physical
violence have operated using the names ; Animal Rights Militia ( ARM ) , Justice Department , Revolutionary Cells -- Animal Liberation brigade ( RCALB ) , Hunt
Retribution Squad ( HRS ) and the Militant Forces Against Huntingdon Life Sciences ( MFAH ) . Some activists have attempted blackmail and other illegal
activities , such as the intimidation campaign to close Darley Oaks farm , which involved hate mail , malicious phonecalls , bomb threats , arson attacks and
property destruction , climaxing in the theft of the corpse of Gladys Hammond , the owners ' mother - in - law , from a Staffordshire grave . Over a thousand
ALF attacks in one year in the UK alone caused £ 2.6 M of damage to property , prompting some experts to state that animal rights now tops the list of causes
that prompt violence in the UK . There are also a growing number of `` open rescues , '' in which liberationists enter businesses to remove animals without
trying to hide their identities .
</item 2>

<item 3>
Animal rights movement
The use of Internet has allowed the animal rights movement to spread transnationally . For example , the Istanbul Animal Rights Movement 's theory and
repertoires of contention draw from those of various countries that have spread through the use of Internet . The Internet is also used by activists to build
community and avoid stigmatization , and may be a preferred means of activism for marginalized members , such as individuals who are fat . In 2001 , Stop
Huntingdon Animal Cruelty ( SHAC ) , an animal rights group founded in the UK with the aim of ending vivisection practices by Huntingdon Life Sciences ( HLS ) ,
published the names of targets associated with HLS on its website , situating the campaign against HLS in a globally accessible central information source that
allowed for increased support and participation by decreasing opportunity cost . SHAC.net listed targets for `` naming and shaming , '' emphasized and sent
email action alerts , and facilitated written and digital communication between activists and targets . When the UK government later prevented SHAC from
publishing reports from the ALF on its website , an activist created the Bite Back website , which was registered in the US and thus allowed the ALF to publish
reports without reprisal .
</item 3>

<item 4>
Animal rights movement
This association continues on into the 21st century , as evidenced by the prominence of vegan punk events such as Fluff Fest in Europe . Michael Socarras of
Greenberg Traurig told the Association of American Medical Colleges : `` There is a very important shift under way in the manner in which many people in law
schools and in the legal profession think about animals . This shift has not yet reached popular opinion . However , in ( the U.S. ) , social change has and can
occur through the courts , which in many instances do not operate as democratic institutions . Therefore , the evolution in elite legal opinion is extremely
significant ... '' Philosophical and legal aims ( edit ) Further information : Main animal rights philosophical approaches and Veganarchism The movement aims to
include animals in the moral community by putting the basic interests of non-human animals on an equal footing with the basic interests of human beings . A
basic interest would be , for example , not being made to suffer pain on behalf of other individual human or non-human animals . The aim is to remove animals
from the sphere of property and to award them personhood ; that is , to see them awarded legal rights to protect their basic interests .
</item 4>

<item 5>
Animal rights movement
, vivisectors ) . Direct action ( edit ) Further information : Direct action , Animal Liberation Front , SPEAK campaign , Stop Huntingdon Animal Cruelty , List
of animal rights groups , Leaderless resistance , and Anarchism and animal rights Timeline of ALF actions : 1976 -- 1999 , 2000 -- 2004 and 2005 -- Present A
fire , claimed by the Oxford Arson Squad , caused £ 500,000 damage to Londbridges boathouse , Oxfordshire on July 4 , 2005 . The movement espouses a number of
approaches , and is bitterly divided on the issue of direct action and violence , with very few activists or writers publicly advocating the latter tactic as a
justified method to use . Most groups reject violence against persons , intimidation , threats , and the destruction of property : for example , the British
Union for the Abolition of Vivisection ( BUAV ) and Animal Aid . These groups concentrate on education and research , including carrying out undercover
investigations of animal - testing facilities .
</item 5>

<item 6>
Animal rights movement
John Lewis , a Deputy Assistant Director for Counterterrorism at the FBI , stated in a 60 Minutes interview that these groups `` have caused over $100 million
worth of damage nationwide '' , and that `` there are more than 150 investigations of eco-terrorist crimes underway '' . `` Animal Enterprise Terrorism Act '' ,
the legislation which allows federal authorities to `` help prevent , better investigate , and prosecute individuals who seek to halt biomedical research
through acts of intimidation , harassment , and violence '' was adopted in the USA in 2006 . It has also been described as having ' a chilling effect ' on free
speech . Inter-movement activity ( edit ) Radical animal rights factions address injustices against a variety of groups , therein emphasizing a connection
between discrimination against humans and discrimination against nonhuman animals . An intersectional orientation is seen online , on websites and social media
, and also in offline activity . In Turkey , animal rights groups commonly join other social movements by aligning with online and offline campaigns . In
Istanbul 's 2013 Gezi Park protests , which began as an environmental movement against urban development efforts , various social movement groups participated .
</item 6>

<item 7>
Animal rights movement
Other early influences include : Upton Sinclair 's 1906 novel The Jungle , which drew attention to obscured slaughterhouse operations ; Henry Salt 's treatises
on nonhuman animal rights ; which drew from human abolitionist arguments for recognizing personhood of people considered to be property ; and the Alcott House
of New England , a community serving as a stop on the Underground Railroad and requiring its residents to eat a vegan diet . Philosopher Peter Singer The
contemporary movement is regarded as having been founded in the UK in the early 1970s by a group of Oxford university post-graduate philosophy students , now
known as the `` Oxford Group '' . The group was led by Rosalind and Stanley Godlovitch , graduate students of philosophy who had recently become vegetarians .
The Godlovitches met John Harris and David Wood , also philosophy graduates , who were soon persuaded of the arguments in favour of animal rights and themselves
became vegetarian . The group began to actively raise the issue with pre-eminent Oxford moral philosophers , including Professor Richard Hare , both personally
and in lectures . Their approach was based not on sentimentality ( `` kindness to dumb animals ' ) , but on the moral rights of animals .
</item 7>

<item 8>
Animal rights movement
It has been noted that the power of the animal rights movement in the United States is centralized in professionalized nonprofit organizations that prefer
moderated goals of welfare reform and tend to be isomorphic . The abolitionist faction diagnoses the problem as one of nonhuman animal use , offers a prognosis
including vegan outreach , and employ action frames including a rational and theoretic focus . Gary Francione , a leader in abolitionism , formed his approach
in response to the traditional movement 's focus on policy reform . Members of the abolitionist faction view policy reform as counterproductive and rely on
nonviolent education and moral suasion in their repertoire of contention . They see the promotion of veganism as a low - opportunity cost means of creating an
antispeciesist culture and posing an economic threat to the animal agriculture industrial complex . The direct action or militant faction includes in its
repertoire of contention property damage , open releases , intimidation , and direct violence . With these , they offer a prognosis to the problem of animal use
that focuses on changing society through force and fear . Animal rights actors often reject this faction , pointing to violence as a counterproductive tactic
that invites repression ( e.g.
</item 8>

<item 9>
Animal rights movement
x . ^ Jump up to : Jonsson , Patrik . `` Tracing an animal - rights philosophy '' , Christian Science Monitor , October 9 , 2001 . Jump up ^ `` Animal law
courses '' Archived March 6 , 2008 , at the Wayback Machine. , Animal Legal Defense Fund . Jump up ^ Dershowitz , Alan . Rights from Wrongs : A Secular Theory
of the Origins of Rights , 2004 , pp. 198 -- 99 , and `` Darwin , Meet Dershowitz , '' The Animals ' Advocate , Winter 2002 , volume 21 . Jump up ^ Smith ,
Wesley J. A Rat Is a Pig Is a Dog Is a Boy : The Human Cost of the Animal Rights Movement , Encounter Books , 2009 , p. 68 ^ Jump up to : `` ' Personhood '
Redefined : Animal Rights Strategy Gets at the Essence of Being Human '' Archived October 19 , 2003 , at the Wayback Machine. , Association of American Medical
Colleges . Retrieved July 12 , 2006 .
</item 9>

<item 10>
Animal rights movement
In the United States , there is an Animal Welfare Act that was produced in 1966 . This law protects animals in acts of research , transportation , and sale .
Generally , animals are protected from any torture , neglect , or killing . There have been many amendments made towards this act to keep it updated . In order
to be charged for animal abuse , there has to be prosecution and a trial . While there is only one act covering the entire United States , there are more
current laws surrounding animal rights , which vary by state . Even though there are policies and severe consequences , the laws are not normally enforced with
as much force or timeliness as regular crime . Strategy and Tactical repertoires ( edit ) Use of New information communication technologies ( ICTs ) ( edit )
New media , such as the Internet and email , have been used by Animal Rights Movement actors and countermovement actors in a variety of capacities . Radical
factions in the movement rely on websites , blogs , podcasts , videos , and online forums to engage in vegan outreach and other mobilization efforts and build
alliances , thus overcoming exclusion by dominant factions . The use of Internet has allowed the animal rights movement to spread transnationally .
</item 10>

<item 11>
Animal rights movement
, the Animal Enterprise Terrorism Act ) and does not economically or politically challenge extant systems . Smaller factions include groups focused around faith
- based animal rights theory and veganarchists , whose approach is characterized by a critique of capitalism on the grounds that it has led to mass nonhuman ,
human , and environmental exploitation . Such factionalizing , researchers have pointed out , is common to social movements and plays a role in sustaining their
health . History ( edit ) Further information : 20th century : Increase in animal use ; animal rights movement , Gary Francione , Tom Regan , Richard D. Ryder ,
and Peter Singer The Animal Rights Movement traces back to the animal protection movement in Victorian England , which was initiated by aristocratic moral
crusaders in response to the poor treatment of urban workhorses and stray dogs .
</item 11>

<item 12>
Animal rights movement
Issues Ahimsa Anarchism Animal cognition Animal consciousness Animal law Animal model Animal rights and the Holocaust Animal product Animal rights movement
Animal testing Animal testing on non-human primates Animals in sport Anthrozoology Anti-hunting Bile bear Bioethics Blood sport Cambridge Declaration on
Consciousness Carnism Cosmetics testing Chick culling Christianity and animal rights Concentrated Animal Feeding Operation Cormorant culling Covance Cruelty to
animals Deep ecology Ethics of eating meat Fox hunting Fur trade Great ape research ban Green Scare Huntingdon Life Sciences Intensive animal farming Ivory
trade Livestock Meat paradox Nafovanny Nonviolence Open rescue Operation Backfire Pain in animals Pain and suffering in laboratory animals Primate trade Seal
hunting Slaughterhouse Stock - free agriculture Toxicology testing Veganism Vegetarianism Western Australian shark cull more . Cases Brown Dog affair Cambridge
University primates McLibel case Pit of despair Silver Spring monkeys University of California Riverside 1985 laboratory raid Unnecessary Fuss Advocates
Academics and writers Carol Adams Tom Beauchamp Marc Bekoff Paola Cavalieri Stephen R.L. Clark Alasdair Cochrane J.M.
</item 12>

<item 13>
Animal rights movement
Rolling Stone , December 10 , 2013 . Books Keith Mann , From Dusk ' Til Dawn : An Insiders View of the Growth of the Animal Liberation Movement ( Puppy Pincher
Press 2007 ) . ISBN 978 - 0 - 9555850 - 0 - 5 Ingrid Newkirk , Free the Animals : The Story of the Animal Liberation Front , Lantern Books , 2000 ) . ISBN 1 -
930051 - 22 - 0 Peter Singer , Ethics into Action : Henry Spira and the Animal Rights Movement ( Lanham , MD : Bowman & Littlefield , 1998 ) . ISBN 0 - 8476 -
9073 - 3 Lawrence Finsen and Susan Finsen , The Animal Rights Movement in America : From Compassion to Respect ( New York : Twayne Publishers , 1994 ) . ISBN 0
- 8057 - 3884 - 3 Gary L. Francione , Rain without Thunder : The Ideology of the Animal Rights Movement ( Philadelphia : Temple University Press , 1996 ) .
</item 13>

<item 14>
Animal rights movement
L. Clark Alasdair Cochrane J.M. Coetzee Priscilla Cohn David DeGrazia Sue Donaldson Josephine Donovan Lawrence Finsen Gary Francione Robert Garner Antoine
Goetschel John Hadley Will Kymlicka Andrew Linzey Dan Lyons Mary Midgley Martha Nussbaum Siobhan O'Sullivan Clare Palmer Tom Regan Bernard Rollin Mark Rowlands
Richard D. Ryder Peter Singer Henry Stephens Salt Steve Sapontzis Gary Steiner Cass Sunstein more . Activists Cleveland Amory Greg Avery Matt Ball Martin
Balluch Barbi twins Brigitte Bardot Bob Barker Gene Baur Frances Power Cobbe Rod Coronado Evandro Costa Karen Davis Chris DeRose Robert Enke John Feldmann Bruce
Friedrich Juliet Gellatley Jordan Halliday Barry Horne Ronnie Lee Lizzy Lind af Hageby Jo - Anne McArthur Bill Maher Keith Mann Dan Mathews Luísa Mell Ingrid
Newkirk Heather Nicholson Alex Pacheco Jill Phipps Craig Rosebraugh Nathan Runkle Henry Spira Kim Stallwood Marianne Thieme Darren Thurston Andrew Tyler Gary
Yourofsky more .
</item 14>

<item 15>
Animal rights movement
ISBN 1 - 56639 - 461 - 9 Harold D. Guither , Animal Rights : History and Scope of a Radical Social Movement ( Carbondale : Southern Illinois University Press ,
1998 ) . ISBN 0 - 8093 - 2199 - 8 James M. Jasper and Dorothy Nelkin , The Animal Rights Crusade : The Growth of a Moral Protest ( New York : The Free Press ,
1992 ) . ISBN 0 - 02 - 916195 - 9 ( hide ) Animal rights Topics Overview Abolitionism Animal protectionism Animal welfare Speciesism Vegaphobia Veganism more .
</item 15>

<item 16>
Animal rights movement
ISSN 1187 - 7863 . doi : 10.1007 / s10806 - 015 - 9593 - 4 . ^ Jump up to : Wrenn , Corey Lee ( 2014 - 04 - 01 ) . `` Abolition Then and Now : Tactical
Comparisons Between the Human Rights Movement and the Modern Nonhuman Animal Rights Movement in the United States '' . Journal of Agricultural and Environmental
Ethics. 27 ( 2 ) : 177 -- 200 . ISSN 1187 - 7863 . doi : 10.1007 / s10806 - 013 - 9458 - 7 . ^ Jump up to : Evans , Erin ( 2010 - 07 - 01 ) . `` Constitutional
Inclusion of Animal Rights in Germany and Switzerland : How Did Animal Protection Become an Issue of National Importance ? '' . Society & Animals . 18 ( 3 ) :
231 -- 250 . ISSN 1568 - 5306 . doi : 10.1163 / 156853010X510762 . Jump up ^ `` Ethics : Animals . ''
</item 16>

<item 17>
Animal rights movement
An inclusive movement with strong group solidarity would decrease opportunity costs associated with participating ( e.g. , social stigmatization , lack of
alternatives , legal persecution ) and thus serve to increase and sustain participation in the movement . Current status of the movement ( edit ) The movement
is no longer viewed as hovering on the fringe . In the 1980s and 1990s , it was joined by a wide variety of academics and professionals , including lawyers ,
physicians , psychologists , veterinarians , and former vivisectionists , and is now a common subject of study in philosophy departments in Europe and North
America . Animal law courses are taught in 92 out of 180 law schools in the U.S. , and the movement has gained the support of senior legal scholars , including
Alan Dershowitz and Laurence Tribe of Harvard Law School . Chapters of animal rights law have been created in several state bar associations , and resolutions
related to animal rights are regularly proposed within the American Bar Association . In the 1980s , the movement became associated with punk subculture and
ideologies , particularly straight edge hardcore punk in the United States and anarcho - punk in the United Kingdom .
</item 17>

<item 18>
Animal rights movement
Animal rights movement - wikipedia Animal rights movement Jump to : navigation , search This article is about the social movement . For the concept , see Animal
rights . For other uses , see Animal liberation ( disambiguation ) . The animal rights movement , sometimes called the animal liberation movement , animal
personhood , or animal advocacy movement , is a social movement which seeks an end to the rigid moral and legal distinction drawn between human and non-human
animals , an end to the status of animals as property , and an end to their use in the research , food , clothing , and entertainment industries . It is one of
the few examples of a social movement that was created , and is to a large extent sustained academically , by philosophers .
</item 18>

<item 19>
Animal rights movement
They soon developed ( and borrowed ) a range of powerful arguments in support of their views , so that Oxford clinical psychologist Richard Ryder , who was
shortly to become part of the group , writes that `` rarely has a cause been so rationally argued and so intellectually well armed . '' It was a 1965 article by
novelist Brigid Brophy in The Sunday Times which was pivotal in helping to spark the movement . Brophy wrote : `` The relationship of Homo sapiens ( humans ) to
the other animals is one of unremitting exploitation . We employ their work ; we eat and wear them . We exploit them to serve our superstitions : whereas we
used to sacrifice them to our gods and tear out their entrails in order to foresee the future , we now sacrifice them to science , and experiment on their
entrail in the hope -- or on the mere offchance -- that we might thereby see a little more clearly into the present . '' The philosophers found this article and
were inspired by its vigorous unsentimental polemic . At about the same time , Ryder wrote three letters to the Daily Telegraph in response to Brophy 's
arguments .
</item 19>

<item 20>
Animal rights movement
Movement Groups Animal Aid Animal Legal Defense Fund Animal Liberation Front British Union for the Abolition of Vivisection Centre for Animals and Social
Justice Chinese Animal Protection Network Direct Action Everywhere Farm Animal Rights Movement Great Ape Project Hunt Saboteurs Association In Defense of
Animals Korea Animal Rights Advocates Last Chance for Animals Mercy for Animals New England Anti-Vivisection Society Oxford Centre for Animal Ethics Oxford
Group People for the Ethical Treatment of Animals United Poultry Concerns more . Parties AAEVP ( Canada ) Animal Justice Party ( Australia ) Animal Welfare
Party ( UK ) PACMA ( Spain ) Party for the Animals ( Netherlands ) Partito Animalista Italiano ( Italy ) Tierschutzpartei ( Germany ) V - Partei3 ( Germany )
People -- Animals -- Nature ( Portugal ) more . Media Books Animals ' Rights : Considered in Relation to Social Progress ( 1894 ) Animals , Men and Morals (
1971 ) Animal Liberation ( 1975 ) The Case for Animal Rights ( 1983 ) The Lives of Animals ( 1999 ) Striking at the Roots ( 2008 ) An American Trilogy ( 2009 )
more .
</item 20>
=== END ITEM id=83cd1ad3350018db ===
