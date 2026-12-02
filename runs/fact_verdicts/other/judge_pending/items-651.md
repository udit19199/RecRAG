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

=== ITEM id=c0aa4e497d106770 ===
Gold sentences and facts:
Sentence 0: `` Ca n't Get You Out of My Head '' is a song recorded by Australian singer Kylie Minogue for her eighth studio album , titled Fever , which she released in 2001 . The song was released in Australia by Parlophone as the lead single from the album on 8 September 2001 . It was released on 17 September 2001 in the United Kingdom . In the United States , the single was released on 18 February 2002 . Jointly written , composed , and produced by Cathy Dennis and Rob Davis , `` Ca n't Get You Out of My Head '' is a midtempo dance - pop song which lyrically details its narrator 's obsession towards her lover . The song is famous for its `` la la la '' hook .
  Fact 0.0: 'Can't Get You Out of My Head' is a song.
  Fact 0.1: 'Can't Get You Out of My Head' is recorded by Australian singer Kylie Minogue.
  Fact 0.2: 'Can't Get You Out of My Head' was recorded for Kylie Minogue's eighth studio album.
  Fact 0.3: The eighth studio album is titled Fever.
  Fact 0.4: Kylie Minogue released Fever in 2001.
  Fact 0.5: 'Can't Get You Out of My Head' was released in Australia by Parlophone.
  Fact 0.6: 'Can't Get You Out of My Head' was released in Australia as the lead single from Fever.
  Fact 0.7: The Australian release of 'Can't Get You Out of My Head' was on 8 September 2001.
  Fact 0.8: 'Can't Get You Out of My Head' was released in the United Kingdom on 17 September 2001.
  Fact 0.9: 'Can't Get You Out of My Head' was released in the United States as a single on 18 February 2002.
  Fact 0.10: 'Can't Get You Out of My Head' was jointly written by Cathy Dennis and Rob Davis.
  Fact 0.11: 'Can't Get You Out of My Head' was jointly composed by Cathy Dennis and Rob Davis.
  Fact 0.12: 'Can't Get You Out of My Head' was jointly produced by Cathy Dennis and Rob Davis.
  Fact 0.13: 'Can't Get You Out of My Head' is a midtempo dance-pop song.
  Fact 0.14: 'Can't Get You Out of My Head' lyrically details its narrator's obsession towards her lover.
  Fact 0.15: The song is famous for its 'la la la' hook.

Retrieved items:
<item 1>
Can't Get You Out of My Head
Denmark SNEP Top Singles number - one singles Canadian Singles Chart number - one singles Number - one singles in Germany Number - one singles in Italy Number -
one singles in New Zealand Number - one singles in Norway Number - one singles in Poland Number - one singles in Romania Number - one singles in Spain Number -
one singles in Scotland Number - one singles in Sweden Number - one singles in Switzerland Parlophone singles Songs written by Cathy Dennis Songs written by Rob
Davis ( musician ) UK Singles Chart number - one singles Torch songs Hidden categories : CS1 Dutch - language sources ( nl ) CS1 French - language sources ( fr
) CS1 German - language sources ( de ) CS1 maint : BOT : original - url status unknown CS1 Greek - language sources ( el ) CS1 Italian - language sources ( it )
CS1 Norwegian - language sources ( no ) CS1 Swedish - language sources ( sv ) Use Australian English from September 2013 All Wikipedia articles written in
Australian English Use dmy dates from September 2013 Articles with hAudio microformats Singlechart usages for Australia Singlechart usages for Austria
Singlechart usages for Flanders Singlechart usages for Wallonia Singlechart usages for Canada Singlechart
</item 1>

<item 2>
Can't Get You Out of My Head
On the chart date of 29 September 2001 , `` Ca n't Get You Out of My Head '' debuted at number one on the UK Singles Chart with first week sales of 306,000
units , while `` Not Such an Innocent Girl '' debuted at number six with first week sales of 35,000 units . It spent four weeks at number one , and a total of
25 weeks inside the top 40 on the chart . The song spent a record - breaking eight weeks at number one on the airplay chart of the country and became the first
to garner 3000 radio plays in a single week . Subsequently , it became the most - played song of 2001 in the region . `` Ca n't Get You Out of My Head '' was
certified platinum by the British Phonographic Industry for shipments of 600,000 units in 2001 . The certification was upgraded to double - platinum in 2015 ,
denoting shipments of 1,200,000 units .
</item 2>

<item 3>
Can't Get You Out of My Head
Single by Kylie Minogue from the album Fever B - side `` Boy '' `` Rendezvous at Sunset '' Released 8 September 2001 ( 2001 - 09 - 08 ) Format CD digital
download Recorded 2001 ; London , England Genre Synthpop dance - pop Length 3 : 50 Label Parlophone Songwriter ( s ) Cathy Dennis Rob Davis Producer ( s ) Cathy
Dennis Rob Davis Kylie Minogue singles chronology `` Your Disco Needs You '' ( 2001 ) `` Ca n't Get You Out of My Head '' ( 2001 ) `` In Your Eyes '' ( 2002 )
`` Your Disco Needs You '' ( 2001 ) `` Ca n't Get You Out of My Head '' ( 2001 ) `` In Your Eyes '' ( 2002 ) Music video `` Ca n't Get You Out of My Head '' on
YouTube `` Ca n't Get You Out of My Head '' is a song recorded by Australian singer Kylie Minogue for her eighth studio album , titled Fever , which she
released in 2001 . The song was released in Australia by Parlophone as the lead single from the album on 8 September 2001 .
</item 3>

<item 4>
Can't Get You Out of My Head
The Guardian . Retrieved 22 July 2013 . Jump up ^ Ivan ( 28 February 2012 ) . `` Ten Years Gone : Kylie Minogue -- Fever '' . Hectic But Eclectic . Retrieved 4
August 2013 . ^ Jump up to : True , Chris . `` Fever - Kylie Minogue '' . AllMusic . Rovi Corporation . Retrieved 16 August 2013 . ^ Jump up to : `` Ca n't Get
You Out of My Head '' . Musicnotes.com . EMI Music Publishing . Retrieved 16 August 2013 . ^ Jump up to : Lynskey , Dorian ( 31 May 2012 ) . `` The best No 1
records : Kylie Minogue -- Ca n't Get You Out of My Head '' . The Guardian . Retrieved 16 August 2013 . ^ Jump up to : `` The People 's Songs - Ca n't Get You
Out of My Head '' . BBC . Retrieved 21 August 2013 .
</item 4>

<item 5>
Can't Get You Out of My Head
`` Limitless Joy : Kylie Minogue Interviewed '' . The Quietus . Retrieved 6 October 2013 . ^ Jump up to : `` I Wrote That : Ca n't Get You Out of My Head '' . M
Magazine . PRS for Music . 26 September 2011 . Retrieved 5 October 2013 . Jump up ^ `` The Kylie hit you ca n't get out of your head '' . BBC . 31 December 2011
. Retrieved 16 August 2013 . ^ Jump up to : Inglis , Sam ( May 2002 ) . `` People + Opinion : Rob Davis '' . Sound on Sound . SOS Publications Group . Archived
from the original on 2004 - 02 - 28 . Retrieved 25 June 2014 . Jump up ^ Dorian , Lynskey ( 21 May 2012 ) . `` The best No 1 records : Kylie Minogue -- Ca n't
Get You Out of My Head '' . The Guardian . Retrieved 22 July 2013 .
</item 5>

<item 6>
Can't Get You Out of My Head
My A&R at the time , Miles Leonard and Jamie Nelson , said , `` We 've got something . Come into the office . We 've got to play you something . '' So I went to
the EMI office , and I had the same reaction you did , about 20 seconds in . I could n't even fathom what I was hearing . It just ... did something . I was
beside myself . Then at the end of the song , panic set in . I was saying `` Are you sure we 've got this song ? Do n't tell me that we do n't ! Is it secured ?
Can we have it ? '' And we did ! And that kick - started a whole different phase in my career . -- Minogue , about her reaction to hearing the demo of the song
. `` Ca n't Get You Out of My Head '' was jointly written , composed , and produced by Cathy Dennis and Rob Davis . Dennis and Davis had been brought together
by British artist manager Simon Fuller , who wanted the duo to come up with a song for British pop group S Club 7 .
</item 6>

<item 7>
Can't Get You Out of My Head
It was released on 17 September 2001 in the United Kingdom . In the United States , the single was released on 18 February 2002 . Jointly written , composed ,
and produced by Cathy Dennis and Rob Davis , `` Ca n't Get You Out of My Head '' is a midtempo dance - pop song which lyrically details its narrator 's
obsession towards her lover . The song is famous for its `` la la la '' hook . In addition to positive reviews from music critics , `` Ca n't Get You Out of My
Head '' found commercial success on a large scale . It peaked at number one on the charts of Austria , Belgium , France , Germany , Italy , Poland , Switzerland
, the United Kingdom , and every other European country excluding Finland . It also topped the charts of Minogue 's native country Australia , Canada and New
Zealand . In the United States , the song peaked at number seven on the US Billboard Hot 100 chart , becoming Minogue 's biggest hit in the region since `` The
Loco - Motion '' . `` Ca n't Get You Out of My Head '' reportedly reached number one in 40 countries across the globe .
</item 7>

<item 8>
Can't Get You Out of My Head
Billboard 's Jason Lipshutz felt that `` the metallic production would n't carry quite as much of its impact if Minogue had attempted to outshine it ; wisely ,
her voice operates alongside it , finding renewed power in its drive '' , concluding that `` almost 15 years after its release , it still sounds fresh , forward
- thinking and alive '' . The Abbey Road Sessions -- version of the song received generally positive reviews . Tim Sendra from AllMusic felt that `` most
interesting reboot '' in the album took place on `` Ca n't Get You Out of My Head , '' saying that the `` insistent strings push the song along with a tightly
coiled electricity that is impossible to resist . '' He also picked the song as a highlight on the album . Sal Cinquemani from Slant Magazine chose the song as
one of the `` standouts '' on the album , saying that its arrangement `` compensate for the lack of synthetic dance beats and vocal effects . '' Tania Zeine
from ARIA Charts described the track as a `` powerful violin ballad with the accompaniment of a large orchestra throughout the remainder . ''
</item 8>

<item 9>
Can't Get You Out of My Head
Through the lyrics of the song , its singer expresses an obsession with an anonymous figure . Dorian Lynskey from The Guardian termed the song a `` mystery ''
as Minogue never reveals the identity of her object of infatuation . The critic suggested that the person Minogue is referring to is either `` a partner , an
evasive one - night stand or someone who does n't know she exists . '' Writing for the same newspaper , Everett True identified a `` darker element '' in the
simple lyrics and felt this sentiment was echoed in Minogue 's restrained vocals . Further , True emphasised that while Minogue 's 1987 single `` I Should Be So
Lucky '' had presented an optimistic romantic future , `` Ca n't Get You Out of My Head '' focuses on an `` unhealthy '' and potentially destructive obsession .
He also noted that in the former song , Minogue played `` the wide - eyed ingénue with alacrity , '' but in the latter song she is aware of the harmful nature
of her infatuation , calling it a `` desire that is wholly dependent on her own self - control . ''
</item 9>

<item 10>
Can't Get You Out of My Head
In late 2012 , `` Ca n't Get You Out of My Head '' was re-recorded by Minogue for inclusion in her orchestral compilation album , The Abbey Road Sessions . On
the album , Minogue reworked 16 of her past songs with an orchestra , which , according to Nick Levine from BBC Music , `` re-imagine them without the disco
glitz and vocal effects . '' The Abbey Road Sessions - version of `` Ca n't Get You Out of My Head '' features a `` more dramatic , fully fleshed out '' musical
arrangement , and follows a pizzicato playing technique , in which the strings of a string instrument are continuously plucked . Critical reception ( edit )
Minogue performing `` Ca n't Get You Out of My Head '' during her 2009 North American For You , For Me Tour . The song received overwhelming critical acclaim ,
subsequently being cited as one of the greatest songs of the 2000s . Chris True from AllMusic picked the song as a highlight of Fever , commenting that it ``
pulses and grooves like no other she 's ( Minogue 's ) recorded . ''
</item 10>

<item 11>
Can't Get You Out of My Head
In 2012 , Priya Elan from NME ranked the song at number four on his `` The Greatest Pop Songs in History '' list , saying : `` It was unlike any song I remember
hearing before . '' In 2012 , The Guardian included the song in their list of `` The Best Number One Records , '' labelling it to be `` sleek , Arctic - blue
minimalism , like an emotionally thwarted retelling of Donna Summer 's `` I Feel Love . '' In the same year , PRS for Music , a UK copyright collection society
and performance rights organisation which collects royalties on behalf of songwriters and composers , named `` Ca n't Get You Out of My Head '' the `` Most
Popular Song of the Decade '' as it received the highest airplay and live covers in the 2000s ( decade ) . Minogue performing `` Ca n't Get You Out of My Head
'' during her KylieX Tour ( 2008 ) .
</item 11>

<item 12>
Can't Get You Out of My Head
The music , excluding the guitar part , was programmed using Korg Triton workstation via MIDI . Dennis later remarked : `` Even though Kylie was n't the first
artist to be offered the song , I do n't believe it was meant to go to anyone other than Kylie , and I do n't believe anyone else would have done the incredible
job she did with it , with the video , looking super-hot ! '' Composition ( edit ) `` Ca n't Get You Out of My Head '' A 21 - second sample of `` Ca n't Get You
Out of My Head '' containing the hook and part of the chorus of the song . The song is known for its `` la la la '' hook . Problems playing this file ? See
media help . `` Ca n't Get You Out of My Head '' is a `` robotic '' midtempo dance - pop song , with a tempo of 126 beats per minute .
</item 12>

<item 13>
Can't Get You Out of My Head
( 2nd ed . ) ISBN 1 - 905287 - 89 - 5 External links ( edit ) A page on `` Ca n't Get You Out of My Head '' at Kylie Minogue 's official website Lyrics of this
song at MetroLyrics Kylie Minogue songs Singles discography Kylie `` I Should Be So Lucky '' `` The Loco - Motion '' `` Je ne sais pas pourquoi '' `` It 's No
Secret '' `` Got to Be Certain '' `` Turn It into Love '' Enjoy Yourself `` Hand on Your Heart '' `` Would n't Change a Thing '' `` Never Too Late '' `` Tears
on My Pillow '' `` Especially for You '' Rhythm of Love `` Better the Devil You Know '' `` Step Back in Time '' `` What Do I Have to Do '' `` Shocked '' Let 's
Get to It `` Word Is Out '' `` Give Me Just a Little More Time '' `` Finer Feelings '' `` If You Were with Me Now '' `` I Guess I Like It Like That '' Greatest
Hits `` What Kind of Fool ( Heard All That Before ) '' `` Celebration '' Kylie Minogue `` Confide in Me '' `` Put Yourself in My Place '' `` Where Is the
Feeling ? ''
</item 13>

<item 14>
Can't Get You Out of My Head
`` Ca n't Get You Out of My Head '' garnered Minogue a number of awards . At the 2001 Top of the Pops Awards ceremony , the song won the award for `` Best
Single . '' At the 2002 ARIA Music Awards ceremony , `` Ca n't Get You Out of My Head '' won the awards for `` Single of the Year '' and `` Highest Selling
Single , '' and Minogue won the `` Outstanding Achievement Award . '' In 2002 , it won a Dutch Edison Award for `` Single of the Year . '' In the same year ,
Dennis and Davis won three awards at the 47th Ivor Novello Awards for their composition of the song ; they won the awards `` The Ivors Dance Award , '' `` Most
Performed Work , '' and `` International Hit of the Year . '' At the inaugural Premios Oye ! in 2002 , the song received a nomination in the category of `` Song
of the Year . '' In the 2007 episode of The Simpsons , `` Homerazzi '' , the track is heard playing in a celebrity - packed nightclub into which Homer storms .
</item 14>

<item 15>
Can't Get You Out of My Head
Ca n't Get You Out of My Head - Wikipedia Ca n't Get You Out of My Head Jump to : navigation , search `` Ca n't Get You Out of My Head '' Single cover used for
CD # 02 and digital releases of the song .
</item 15>

<item 16>
Can't Get You Out of My Head
: 26 Digital download `` Ca n't Get You Out of My Head '' -- 3 : 52 `` Boy '' -- 3 : 48 Charts ( edit ) Weekly charts ( edit ) Chart ( 2001 -- 02 ) Peak
position Australia ( ARIA ) Austria ( Ö3 Austria Top 40 ) Belgium ( Ultratop 50 Flanders ) Belgium ( Ultratop 50 Wallonia ) Brazil ( ABPD ) Canada ( Canadian
Hot 100 ) Denmark ( Tracklisten ) Finland ( Suomen virallinen lista ) 5 France ( SNEP ) Germany ( Official German Charts ) Greece ( IFPI Greece ) Ireland ( IRMA
) Italy ( FIMI ) Netherlands ( Single Top 100 ) New Zealand ( Recorded Music NZ ) Norway ( VG - lista ) Poland ( Polish Singles Chart ) Portugal ( Billboard )
Romania ( Romanian Top 100 ) Scotland ( Official Charts Company ) South Africa ( RiSA ) Spain ( PROMUSICAE ) Sweden ( Sverigetopplistan ) Switzerland (
Schweizer Hitparade ) UK Singles ( Official Charts Company ) US Billboard Hot 100 7 US Adult Top 40 ( Billboard ) 23 US Dance Club Songs ( Billboard )
</item 16>

<item 17>
Can't Get You Out of My Head
The song was recorded using Cubase music software , which Davis ran on his Mac computer . Davis began playing an acoustic guitar and ran a 125 beats per minute
drum loop , on which Dennis , herself a singer who had enjoyed chart success in the United States , began singing the line `` I just ca n't get you out of my
head '' in the key of D minor . After three and a half hours , the demo was recorded and the vocals were laid afterwards . Dennis called their recording setup
for the song `` the most primitive set - up you could imagine ! Different producers work in different ways . But it 's good to be reminded you do n't have to be
reliant on equipment . A song is about melody and lyrics and being able to take something away in your memory that is going to haunt you . '' She also regarded
their production as a `` very natural and fluid process , '' saying : `` We know how hard we work sometimes to write songs and then spend months picking them to
pieces , but this was the easiest process , the chemicals were all happy and working together . ''
</item 17>

<item 18>
Can't Get You Out of My Head
The music video served as an inspiration for Morley while writing his book Words and Music : the history of pop in the shape of a city . In the book , Morley ``
turned the lonely drive she ( Minogue ) made in the song 's video towards a city ( ... ) into a fictional history of music , '' referring to the opening
sequence of the music video . The critic takes a ride with Minogue through a city and encounters various musicians and artists like the ghost of Elvis Presley ,
and Madonna , Kraftwerk , and ( Ludwig ) Wittgenstein . Academics Diane Railton and Paul Weston , in their 2005 essay Naughty Girls and Red Blooded Women (
Representations of Female Heterosexuality in Music Video ) , contrasted the music video of `` Ca n't Get You Out of My Head '' with that of American singer
Beyoncé 's 2003 single `` Baby Boy . ''
</item 18>

<item 19>
Can't Get You Out of My Head
`` Catch My Disease '' by Ben Lee ( 2005 ) `` Black Fingernails , Red Wine '' by Eskimo Joe ( 2006 ) `` Straight Lines '' by Silverchair ( 2007 ) `` Sweet About
Me '' by Gabriella Cilmi ( 2008 ) `` Walking on a Dream '' by Empire of the Sun ( 2009 ) `` Big Jet Plane '' by Angus & Julia Stone ( 2010 ) `` Somebody That I
Used to Know '' by Gotye featuring Kimbra ( 2011 ) Retrieved from `` https://en.wikipedia.org/w/index.php?title=Can%27t_Get_You_Out_of_My_Head&oldid=838110772
'' Categories : Kylie Minogue songs 2001 singles 2002 singles 2001 songs ARIA Award - winning songs Billboard Dance Club Songs number - one singles Dance - pop
songs Single Top 100 number - one singles European Hot 100 Singles number - one singles Irish Singles Chart number - one singles Number - one singles in
Australia Number - one singles in Austria Number - one singles in Denmark SNEP Top Singles number - one singles Canadian Singles Chart number - one singles
Number - one
</item 19>

<item 20>
Can't Get You Out of My Head
In 2013 , a survey of 700 people was conducted as part of the Manchester Science Festival to find out which song they considered the `` catchiest , '' and `` Ca
n't Get You Out of My Head '' topped the poll . Lee Barron , in his essay The Seven Ages of Kylie Minogue : Postmodernism , Identity , and Performative Mimicry
, noted that the song `` further established Minogue 's cultural and commercial relevance in the new millennium . '' He remarked that the song `` with its
hypnotic ' la la la ' refrain and the deceptively uncomplicated , catchily repetitive beats and synth - sound , marked yet another clearly defined image
transformation from the camp - infused Light Years to an emphasis upon a cool , machine - like sexuality , a trait clearly identifiable within the promotional
video for ' Ca n't Get You Out of My Head . '
</item 20>
=== END ITEM id=c0aa4e497d106770 ===

=== ITEM id=15cf11dc6e8877a7 ===
Gold sentences and facts:
Sentence 0: On 19 February 2007 Disney lost a court case in Los Angeles which ruled their `` misguided claims '' to dispute the licensing agreements with Slesinger , Inc. were unjustified , but a federal ruling of 28 September 2009 , again from Judge Florence - Marie Cooper , determined that the Slesinger family had granted all trademark and copyright rights to Disney , although Disney must pay royalties for all future use of the characters . Both parties have expressed satisfaction with the outcome .
  Fact 0.0: On 19 February 2007, Disney lost a court case in Los Angeles.
  Fact 0.1: That court ruled that Disney's misguided claims to dispute the licensing agreements with Slesinger, Inc. were unjustified.
  Fact 0.2: A federal ruling of 28 September 2009 was again from Judge Florence-Marie Cooper.
  Fact 0.3: The federal ruling of 28 September 2009 determined that the Slesinger family had granted all trademark and copyright rights to Disney.
  Fact 0.4: Disney must pay royalties for all future use of the characters.
  Fact 0.5: Both parties have expressed satisfaction with the outcome.

Retrieved items:
<item 1>
Winnie-the-Pooh
17 February 2007 . Retrieved 15 May 2008 . Jump up ^ James , Meg ( 29 September 2009 ) . `` Pooh rights belong to Disney , judge rules '' . Los Angeles Times .
Retrieved 5 October 2009 . Jump up ^ Shea , Joe ( 4 October 2009 ) . `` The gordian knot of Pooh rights is finally untied in federal court '' . The American
Reporter . Retrieved 5 October 2009 . Jump up ^ `` Hastings Marionettes : Will Open Holiday Season at Guild Theatre on Saturday '' . The New York Times . 22
December 1931 . p. 28 . Jump up ^ `` Ian Carmichael And Full Cast -- The House at Pooh Corner -- HMV Junior Record Club -- UK -- 7EG 117 '' . 45cat. 23 July
2010 . Retrieved 5 November 2011 . Jump up ^ `` Winnie the Pooh '' . OCLC WorldCat . Retrieved 15 January 2016 .
</item 1>

<item 2>
Winnie-the-Pooh
A further special story , Winnie - the - Pooh Meets the Queen , was published in 2016 to mark the 90th anniversary of Milne 's creation and the 90th birthday of
Elizabeth II . It sees Winnie the Pooh meet the Queen at Buckingham Palace . Stephen Slesinger On 6 January 1930 , Stephen Slesinger purchased US and Canadian
merchandising , television , recording and other trade rights to the `` Winnie - the - Pooh '' works from Milne for a $1000 advance and 66 % of Slesinger 's
income , creating the modern licensing industry . By November 1931 , Pooh was a $50 million - a-year business . Slesinger marketed Pooh and his friends for more
than 30 years , creating the first Pooh doll , record , board game , puzzle , US radio broadcast ( NBC ) , animation , and motion picture film . Red shirt Pooh
The first time Pooh and his friends appeared in colour was 1932 , when he was drawn by Slesinger in his now - familiar red shirt and featured on an RCA Victor
picture record .
</item 2>

<item 3>
Winnie-the-Pooh
OCLC WorldCat . Retrieved 15 January 2016 . Jump up ^ `` Tigger comes to the forest : and other stories '' . OCLC WorldCat . Retrieved 15 January 2016 . Jump up
^ `` His Master 's Voice Speaks Again '' . Playthings . November 1932 . Jump up ^ Fleming Jr. , Mike . `` Disney Sets Live - Action ' Winnie The Pooh ' Film ;
Alex Ross Perry To Write '' . Deadline . Retrieved 6 April 2015 . Jump up ^ Lincoln , Ross A. ( 18 November 2016 ) . `` Marc Forster To Helm Live - Action '
Christopher Robin ' Based On ' Winnie The Pooh ' Character '' . Deadline . Jump up ^ `` Russian animation in letters and figures `` Winnie the Pooh '' `` .
Animator.ru . Retrieved 9 March 2015 . Jump up ^ Biography : Willie Rushton . BBC . Retrieved 11 March 2015 . Jump up ^ `` Mini Adventures of Winnie the Pooh ''
. IMDb.
</item 3>

<item 4>
Winnie-the-Pooh
The bear is such a popular character in Poland that a Warsaw street is named for him , Ulica Kubusia Puchatka . There is also a street named after him in
Budapest ( Micimackó utca ) . In music , Kenny Loggins wrote the song `` House at Pooh Corner '' , which was originally recorded by the Nitty Gritty Dirt Band .
Loggins later rewrote the song as `` Return to Pooh Corner '' , featuring on the album of the same name in 1991 . In Italy , a pop band took their name from
Winnie , and were titled Pooh . In Estonia there is a punk / metal band called Winny Puhh . In the `` sport '' of Poohsticks , competitors drop sticks into a
stream from a bridge and then wait to see whose stick will cross the finish line first . Though it began as a game played by Pooh and his friends in the book
The House at Pooh Corner and later in the films , it has crossed over into the real world : a World Championship Poohsticks race takes place in Oxfordshire each
year .
</item 4>

<item 5>
Winnie-the-Pooh
Jump up ^ `` The Curse of Pooh . '' Fortune . Jump up ^ `` The Pooh Files '' The Albion Monitor . Jump up ^ Nelson , Valerie J ( 20 July 2007 ) . `` Shirley
Slesinger Lasswell , 84 ; fought Disney over Pooh royalties '' . Los Angeles Times . Retrieved 14 August 2007 . Jump up ^ `` Judge dismisses Winnie the Pooh
lawsuit '' The Disney Corner . Jump up ^ James , Meg ( 26 September 2007 ) . `` Disney wins lawsuit ruling on Pooh rights '' . Los Angeles Times . Retrieved 26
September 2007 . Jump up ^ `` Winnie the Pooh goes to court '' USA Today Jump up ^ `` USATODAY.com -- Justices wo n't hear copyright appeal by relative of
Winnie the Pooh '' . USA Today . Associated Press . Jump up ^ `` Disney loses court battle in Winnie the Pooh copyright case '' . ABC News . 17 February 2007 .
Retrieved 15 May 2008 .
</item 5>

<item 6>
Winnie-the-Pooh
The Brain of Pooh Disney franchise Hundred Acre Wood The Many Adventures of Winnie the Pooh attraction More Songs from Pooh Corner Pooh 's Hunny Hunt Poohsticks
Return to Pooh Corner The Tao of Pooh The Te of Piglet Eeyore 's Birthday Party Winnipeg the Bear Goodbye Christopher Robin Teddy bears Manufacturers Build -
A-Bear Workshop Chad Valley J.K. Farnell Gund Ideal Toy Company Margarete Steiff GmbH Merrythought Teddy Atelier Stursberg Teddy - Hermann Ty Inc . Vermont
Teddy Bear Company Types AG Bear Beanie Babies Boyds Bears Care Bears Coffee Bean Bears Forever Friends Freddy Teddy Gund Snuffles Holiday Beanie Babies Me to
You Bears WereBears Museums Dorset Teddy Bear Museum Teddy bear museum Teddy Bear Museum of Naples Famous teddies Aloysius Archibald Ormsby - Gore Benjamin Bear
Berlino Duffy the Disney Bear Corduroy Fozzie Bear Freddy Fazbear Grizzly Teddy Lotso Microsoft Bear Misha Nassur Nev Paddington Bear Pooky Pudsey Bear
Rilakkuma Roosevelt Rupert Bear Rupert ( Family Guy ) Smokey Sooty SuperTed Teddy ( Mr. Bean ) Teddy
</item 6>

<item 7>
Winnie-the-Pooh
The bear cub was purchased from a hunter for $20 by Canadian Lieutenant Harry Colebourn in White River , Ontario , Canada , while en route to England during the
First World War . He named the bear `` Winnie '' after his adopted hometown in Winnipeg , Manitoba . `` Winnie '' was surreptitiously brought to England with
her owner , and gained unofficial recognition as The Fort Garry Horse regimental mascot . Colebourn left Winnie at the London Zoo while he and his unit were in
France ; after the war she was officially donated to the zoo , as she had become a much loved attraction there . Pooh the swan appears as a character in its own
right in When We Were Very Young . In the first chapter of Winnie - the - Pooh , Milne offers this explanation of why Winnie - the - Pooh is often called simply
`` Pooh '' : But his arms were so stiff ... they stayed up straight in the air for more than a week , and whenever a fly came and settled on his nose he had to
blow it off . And I think -- but I am not sure -- that that is why he is always called Pooh .
</item 7>

<item 8>
Winnie-the-Pooh
Winnie the Pooh , included in Pooh 's Heffalump Halloween Movie 1998 : A Winnie the Pooh Thanksgiving , included in Seasons of Giving 1999 : A Valentine for You
Direct - to - video shorts 1990 : Winnie the Pooh 's ABC of Me Direct - to - video features 1997 : Pooh 's Grand Adventure : The Search for Christopher Robin
1999 : Seasons of Giving * 2001 : The Book of Pooh : Stories from the Heart 2002 : A Very Merry Pooh Year * 2004 : Springtime with Roo 2005 : Pooh 's Heffalump
Halloween Movie 2007 : Super Sleuth Christmas Movie 2009 : Tigger & Pooh and a Musical Too 2010 : Super Duper Super Sleuths These features integrate stories
from The New Adventures of Winnie the Pooh and / or holiday specials with new footage . Legacy A plaque on Winnie - the - Pooh Street ( ulica Kubusia Puchatka )
in Warsaw Winnie the Pooh has inspired multiple texts to explain complex philosophical ideas .
</item 8>

<item 9>
Winnie-the-Pooh
Milne . Disney adaptations Theatrical shorts 1966 : Winnie the Pooh and the Honey Tree 1968 : Winnie the Pooh and the Blustery Day 1974 : Winnie the Pooh and
Tigger Too 1981 : Winnie the Pooh Discovers the Seasons 1983 : Winnie the Pooh and a Day for Eeyore Theatrical feature films 1977 : The Many Adventures of
Winnie the Pooh ( compilation of Honey Tree , Blustery Day , and Tigger Too ) 2000 : The Tigger Movie 2003 : Piglet 's Big Movie 2005 : Pooh 's Heffalump Movie
2011 : Winnie the Pooh A live action film is in development with screenwriter Alex Ross Perry on board to write the screenplay and Marc Forster to direct . The
story is planned to focus on an adult Christopher Robin returning to the Hundred Acre Wood .
</item 9>

<item 10>
Winnie-the-Pooh
Clockwise from bottom left : Tigger , Kanga , Edward Bear ( `` Winnie - the - Pooh '' ) , Eeyore , and Piglet . Roo was lost long ago ; the other characters
were made up for the stories . A.A. Milne named the character Winnie - the - Pooh after a teddy bear owned by his son , Christopher Robin Milne , who was the
basis for the character Christopher Robin . The rest of Christopher Robin Milne 's toys -- Piglet , Eeyore , Kanga , Roo and Tigger -- were incorporated into
Milne 's stories . Two more characters , Owl and Rabbit , were created by Milne 's imagination , while Gopher was added to the Disney version . Christopher
Robin 's toy bear is on display at the Main Branch of the New York Public Library in New York City . Harry Colebourn and Winnie , 1914 Christopher Milne had
named his toy bear after Winnie , a Canadian black bear he often saw at London Zoo , and `` Pooh '' , a swan they had met while on holiday .
</item 10>

<item 11>
Winnie-the-Pooh
) Winnie the Pooh and Christmas Too ( 1991 ) Boo to You Too ! Winnie the Pooh ( 1996 ) A Winnie the Pooh Thanksgiving ( 1998 ) A Valentine for You ( 1999 )
Video games Winnie the Pooh in the Hundred Acre Wood ( 1986 ) Disney 's Animated Storybook Winnie the Pooh and the Honey Tree ( 1995 ) Winnie the Pooh and
Tigger Too ( 1999 ) Kingdom Hearts ( 2002 onwards Ready to Read with Pooh ( 1997 ) Tigger 's Honey Hunt ( 2000 ) Piglet 's Big Game ( 2003 ) Winnie the Pooh 's
Rumbly Tumbly Adventure ( 2005 ) Disney Friends ( 2007 ) Winnie the Pooh 's Home Run Derby ( 2007 ) Songs `` Winnie the Pooh '' ( 1966 ) `` Up ,
</item 11>

<item 12>
Winnie-the-Pooh
These have included theatrical featurettes , television series , and direct - to - video films , as well as the theatrical feature - length films The Tigger
Movie , Piglet 's Big Movie , Pooh 's Heffalump Movie , and Winnie the Pooh . Merchandising revenue dispute Pooh videos , soft toys , and other merchandise
generate substantial annual revenues for Disney . The size of Pooh stuffed toys ranges from Beanie and miniature to human - sized . In addition to the stylised
Disney Pooh , Disney markets Classic Pooh merchandise which more closely resembles E.H. Shepard 's illustrations . In 1991 , Stephen Slesinger , Inc. filed a
lawsuit against Disney which alleged that Disney had breached their 1983 agreement by again failing to accurately report revenue from Winnie the Pooh sales .
Under this agreement , Disney was to retain approximately 98 % of gross worldwide revenues while the remaining 2 % was to be paid to Slesinger . In addition ,
the suit alleged that Disney had failed to pay required royalties on all commercial exploitation of the product name .
</item 12>

<item 13>
Winnie-the-Pooh
Winnie the Pooh and the Blustery Day ( 1968 ) Winnie - the - Pooh ( 1969 ) Winnie - the - Pooh Pays a Visit ( 1971 ) Winnie - the - Pooh and a Busy Day ( 1972 )
Winnie the Pooh and Tigger Too ( 1974 ) Winnie the Pooh and a Day for Eeyore ( 1983 ) Short films Winnie the Pooh Discovers the Seasons ( 1981 ) Feature films
Walt Disney Animation Studios films The Many Adventures of Winnie the Pooh ( 1977 ) Winnie the Pooh ( 2011 ) DisneyToon Studios films The Tigger Movie ( 2000 )
Piglet 's Big Movie ( 2003 ) Pooh 's Heffalump Movie ( 2005 ) Live - action remake Christopher Robin ( 2018 ) Direct - to - video films Pooh 's Grand Adventure
: The Search for Christopher Robin ( 1997 ) Winnie the Pooh : Seasons of Giving ( 1999 ) The Book of Pooh : Stories from the Heart ( 2001 ) Winnie the Pooh : A
Very Merry
</item 13>

<item 14>
Winnie-the-Pooh
Parker Brothers introduced A.A. Milne 's Winnie - the - Pooh Game in 1933 , again with Pooh in his red shirt . In the 1940s , Agnes Brush created the first
plush dolls with Pooh in his red shirt . Shepard had drawn Pooh with a shirt as early as the first Winnie - The - Pooh book , which was subsequently coloured
red in later coloured editions . Disney ownership era ( 1966 -- present ) Main article : Winnie the Pooh ( franchise ) After Slesinger 's death in 1953 , his
wife , Shirley Slesinger Lasswell , continued developing the character herself . In 1961 , she licensed rights to Walt Disney Productions in exchange for
royalties in the first of two agreements between Stephen Slesinger , Inc. and Disney . The same year , A.A. Milne 's widow , Daphne Milne , also licensed
certain rights , including motion picture rights , to Disney . Since 1966 , Disney has released numerous animated productions starring Winnie the Pooh and
related characters .
</item 14>

<item 15>
Winnie-the-Pooh
Though the Disney corporation was sanctioned by a judge for destroying forty boxes of evidential documents , the suit was later terminated by another judge when
it was discovered that Slesinger 's investigator had rummaged through Disney 's garbage to retrieve the discarded evidence . Slesinger appealed the termination
, and on 26 September 2007 , a three - judge panel upheld the lawsuit dismissal . After the Copyright Term extension Act of 1998 , Clare Milne , Christopher
Milne 's daughter , attempted to terminate any future US copyrights for Stephen Slesinger , Inc . After a series of legal hearings , Judge Florence - Marie
Cooper of the US District Court in California found in favour of Stephen Slesinger , Inc. , as did the United States Court of Appeals for the Ninth Circuit . On
26 June 2006 , the US Supreme Court refused to hear the case , sustaining the ruling and ensuring the defeat of the suit . On 19 February 2007 Disney lost a
court case in Los Angeles which ruled their `` misguided claims '' to dispute the licensing agreements with Slesinger , Inc.
</item 15>

<item 16>
Winnie-the-Pooh
Winnie - the - Pooh - wikipedia Winnie - the - Pooh Jump to : navigation , search `` Pooh '' redirects here . For other uses , see Pooh ( disambiguation ) . ``
Hunny '' redirects here . For the food , see Honey . This article is about the fictional character . For the songwriter , see Poo Bear . For other uses , see
Winnie - the - Pooh ( disambiguation ) . Winnie - the - Pooh Pooh in an illustration by E.H. Shepard First appearance When We Were Very Young ( 1924 ) ( As
Edward Bear ) Winnie - the - Pooh ( As Winnie - the - Pooh ) Created by A.A. Milne Information Gender Male Winnie - the - Pooh , also called Pooh Bear , is a
fictional anthropomorphic teddy bear created by English author A.A. Milne . The first collection of stories about the character was the book Winnie - the - Pooh
( 1926 ) , and this was followed by The House at Pooh Corner ( 1928 ) .
</item 16>

<item 17>
Winnie-the-Pooh
Oxford : Oxford University Press . Jump up ^ Kennedy , Maev ( 4 October 2009 ) . `` Pooh sequel returns Christopher Robin to Hundred Acre Wood '' . The Guardian
. UK . p. 15 . access - date = requires url = ( help ) Jump up ^ `` Winnie - the - Pooh sequel details revealed '' . Retrieved 18 October 2016 . Jump up ^ ``
Listen to the moment Winnie - the - Pooh meets penguin friend in new book '' . BBC News . 19 September 2016 . Jump up ^ `` Winnie the Pooh meets the Queen in a
new story '' . BBC News . 19 September 2016 . Jump up ^ `` The Merchant of Child '' . Fortune . November 1931 . p. 71 . Jump up ^ McElway , St. Claire ( 26
October 1936 ) . `` The Literary Character in Business & Commerce '' . The New Yorker . Jump up ^ `` The Curse of Pooh . '' Fortune .
</item 17>

<item 18>
Winnie-the-Pooh
Jump up ^ `` Mini Adventures of Winnie the Pooh '' . IMDb. 22 August 2011 . Retrieved 15 January 2016 . Jump up ^ spiked - culture Article Pooh - poohing
postmodernism . Spiked-online.com . Retrieved 12 February 2011 . Jump up ^ Sonderbooks Book Review of Pooh and the Philosophers . Sonderbooks.com ( 20 April
2004 ) . Retrieved 12 February 2011 . Jump up ^ `` ICONS of England -- the 100 ICONS as voted by the public '' . Culture 24 News . 20 July 2015 . Jump up ^ ``
Top - Earning Fictional Characters '' . Forbes ( New York ) . 25 September 2003 . Retrieved 11 November 2012 . ^ Jump up to : `` Pooh joins Hollywood Walk of
Fame '' . BBC . Retrieved 24 November 2014 Jump up ^ `` Google Maps '' . Google Maps . 1 January 1970 . Retrieved 9 March 2015 .
</item 18>

<item 19>
Winnie-the-Pooh
Benjamin Hoff used Milne 's characters in The Tao of Pooh and The Te of Piglet to explain Taoism . Similarly , Frederick Crews wrote essays about the Pooh books
in abstruse academic jargon in The Pooh Perplex and Postmodern Pooh to satirise a range of philosophical approaches . Pooh and the Philosophers by John T.
Williams uses Winnie the Pooh as a backdrop to illustrate the works of philosophers including Descartes , Kant , Plato and Nietzsche . One of the best known
characters in British children 's literature , a 2011 poll saw Winnie the Pooh voted onto the list of icons of England . Forbes magazine ranked Pooh the most
valuable fictional character in 2002 , with merchandising products alone generating more than $5.9 billion that year . In 2005 , Pooh generated $6 billion , a
figure surpassed by only Mickey Mouse . In 2006 , Pooh received a star on the Hollywood Walk of Fame , marking the 80th birthday of Milne 's creation .
</item 19>

<item 20>
Winnie-the-Pooh
were unjustified , but a federal ruling of 28 September 2009 , again from Judge Florence - Marie Cooper , determined that the Slesinger family had granted all
trademark and copyright rights to Disney , although Disney must pay royalties for all future use of the characters . Both parties have expressed satisfaction
with the outcome . Adaptations Theatre Winnie - the - Pooh at the Guild Theater Sue Hastings Marionettes , 1931 Winnie - the - Pooh , a play in three acts
Dramatized by Kristin Sergel , Dramatic Publishing Company , 1957 Winnie - the - Pooh , a musical comedy in two acts Lyrics by A.A. Milne and Kristin Sergel ,
Music by Allan Jay Friedman , Book by Kristin Sergel , Dramatic Publishing Company , 1964 A Winnie - the - Pooh Christmas Tail , In Which Winnie - the - Pooh
and His Friends Help Eeyore Have a Very Merry Christmas ( Or a Very Happy Birthday . ) Book , Music and Lyrics by James W. Rogers , Dramatic Publishing Company
, 1977 `` Bother !
</item 20>
=== END ITEM id=15cf11dc6e8877a7 ===

=== ITEM id=cf0855b09ff6ba3e ===
Gold sentences and facts:
Sentence 0: Published Serialized in The National Era for ten months , beginning with the June 5 , 1851 issue . Published as a book in two volumes on March 20 , 1852 , John P. Jewett and Company .
  Fact 0.0: Uncle Tom's Cabin was serialized in The National Era for ten months.
  Fact 0.1: The serialization of Uncle Tom's Cabin in The National Era began with the June 5, 1851 issue.
  Fact 0.2: Uncle Tom's Cabin was published as a book in two volumes on March 20, 1852.
  Fact 0.3: The book edition of Uncle Tom's Cabin was published by John P. Jewett and Company.
Sentence 1: Uncle Tom 's Cabin first appeared as a 40 - week serial in The National Era , an abolitionist periodical , starting with the June 5 , 1851 , issue . It was originally intended as a shorter narrative that would run for only a few weeks . Stowe expanded the story significantly , however , and it was instantly popular , such that several protests were sent to the Era office when she missed an issue . Because of the story 's popularity , the publisher John P. Jewett contacted Stowe about turning the serial into a book . While Stowe questioned if anyone would read Uncle Tom 's Cabin in book form , she eventually consented to the request .
  Fact 1.0: Uncle Tom's Cabin first appeared as a 40-week serial in The National Era.
  Fact 1.1: The National Era was an abolitionist periodical.
  Fact 1.2: The serial started with the June 5, 1851 issue.
  Fact 1.3: Uncle Tom's Cabin was originally intended as a shorter narrative that would run for only a few weeks.
  Fact 1.4: Harriet Beecher Stowe expanded the story significantly.
  Fact 1.5: The expanded story was instantly popular.
  Fact 1.6: Several protests were sent to the National Era office when Stowe missed an issue.
  Fact 1.7: The publisher John P. Jewett contacted Stowe about turning the serial into a book because of the story's popularity.
  Fact 1.8: Stowe questioned whether anyone would read Uncle Tom's Cabin in book form.
  Fact 1.9: Stowe eventually consented to the request to publish the story as a book.
Sentence 2: Uncle Tom 's Cabin Uncle Tom 's Cabin , Boston edition Author Harriet Beecher Stowe Original title Uncle Tom 's Cabin ; or , Life Among the Lowly Illustrator Hammatt Billings ( 1st edition ) Country United States Language English Genre Novel Published Serialized in The National Era for ten months , beginning with the June 5 , 1851 issue . Published as a book in two volumes on March 20 , 1852 , John P. Jewett and Company . Followed by A Key to Uncle Tom 's Cabin ( 1853 )
  Fact 2.0: The infobox author of Uncle Tom's Cabin is Harriet Beecher Stowe.
  Fact 2.1: The original title of Uncle Tom's Cabin is Uncle Tom's Cabin; or, Life Among the Lowly.
  Fact 2.2: The illustrator of the 1st edition of Uncle Tom's Cabin is Hammatt Billings.
  Fact 2.3: Uncle Tom's Cabin is from the United States.
  Fact 2.4: Uncle Tom's Cabin is written in English.
  Fact 2.5: Uncle Tom's Cabin is a novel.
  Fact 2.6: Uncle Tom's Cabin was serialized in The National Era for ten months, beginning with the June 5, 1851 issue.
  Fact 2.7: Uncle Tom's Cabin was published as a book in two volumes on March 20, 1852, by John P. Jewett and Company.
  Fact 2.8: Uncle Tom's Cabin is followed by A Key to Uncle Tom's Cabin (1853).
  Fact 2.9: The infobox includes an image of the Boston edition of Uncle Tom's Cabin.

Retrieved items:
<item 1>
Uncle Tom's Cabin
Later , it was translated into almost every major language , including Chinese ( with translator Lin Shu creating the first Chinese translation of an American
novel in 1901 ) and Amharic ( with the 1930 translation created in support of Ethiopian efforts to end the suffering of blacks in that nation ) . The book was
so widely read that Sigmund Freud reported a number of patients with sado - masochistic tendencies who he believed had been influenced by reading about the
whipping of slaves in Uncle Tom 's Cabin . A short article which was published in the oficial newspaper of the Salvadoran government in July 22 , 1853 praised
Harriet Beecher Stowe and her book 's success . Literary significance and criticism As the first widely read political novel in the United States , Uncle Tom 's
Cabin greatly influenced development of not only American literature but also protest literature in general . Later books which owe a large debt to Uncle Tom 's
Cabin include The Jungle by Upton Sinclair and Silent Spring by Rachel Carson . Eliza crosses the Ohio on the cover of Pictures and Stories from Uncle Tom 's
Cabin , Boston : John P. Jewett & Co. , 1853 .
</item 1>

<item 2>
Uncle Tom's Cabin
In the decade between the publication of Uncle Tom 's Cabin and the start of the American Civil War , between twenty and thirty anti-Tom books were published .
Among these novels are two books titled Uncle Tom 's Cabin As It Is ( one by W.L. Smith and the other by C.H. Wiley ) and a book by John Pendleton Kennedy .
More than half of these anti-Tom books were written by white women , with Simms commenting at one point about the `` Seemingly poetic justice of having the
Northern woman ( Stowe ) answered by a Southern woman . '' Dramatic adaptations George Aiken 's original manuscript for his stage adaptation of Uncle Tom 's
Cabin , 1852 . From the George C. Howard and Family Collection at the Harry Ransom Center . Tom shows Main article : Tom show Even though Uncle Tom 's Cabin was
the best - selling novel of the 19th century , far more Americans of that time saw the story as a stage play or musical than read the book .
</item 2>

<item 3>
Uncle Tom's Cabin
4 ( January 1960 ) , pp. 421 -- 433 . Jump up ^ The Classic Text : Harriett Beecher Stowe . University of Wisconsin - Milwaukee Library . Special collection
page on traditions and interpretations of Uncle Tom 's Cabin . Retrieved May 15 , 2007 . Archived May 16 , 2008 , at the Wayback Machine . ^ Jump up to : Uncle
Tom 's Cabin , introduction by Amanda Claybaugh , Barnes and Noble Classics , New York , 2003 , p. xvii . Jump up ^ A.M. Arnett , `` Review of James Baird
Weaver by Fred Emory Haynes '' , Political Science Quarterly , Vol. 35 , No. 1 ( March 1920 ) , pp. 154 -- 157 ; and profile of James Baird Weaver Archived
January 2 , 2007 , at the Wayback Machine. , accessed February 17 , 2007 . Jump up ^ Nassau Senior , quoted in Ephraim Douglass Adams , Great Britain and the
American Civil War ( 1958 ) , p. 33 .
</item 3>

<item 4>
Uncle Tom's Cabin
13 . ^ Jump up to : Darryl Lorenzo Wellington , `` Uncle Tom 's Shadow '' , The Nation , December 25 , 2006 . Jump up ^ Smylie , James H. `` Uncle Tom 's Cabin
Revisited : the Bible , the Romantic Imagination , and the Sympathies of Christ . '' American Presbyterians 1995 73 ( 3 ) : 165 -- 175 . ISSN 0886 - 5159 . ^
Jump up to : Bellin , Joshua D. `` Up to Heaven 's Gate , down in Earth 's Dust : the Politics of Judgment in Uncle Tom 's Cabin '' , American Literature 1993
65 ( 2 ) : 275 -- 295 . ISSN 0002 - 9831 Fulltext online at Jstor and Ebsco . ^ Jump up to : Grant , David , `` Uncle Tom 's Cabin and the Triumph of Republican
Rhetoric '' , New England Quarterly 1998 71 ( 3 ) : 429 -- 448 . ISSN 0028 - 4866 Fulltext online at Jstor .
</item 4>

<item 5>
Uncle Tom's Cabin
Uncle Tom 's Cabin : or Life among the lowly ; frontispiece by John Gilbert ; ornamental title - page by Phiz ; and 130 engravings on wood by Matthew Urlwin
Sears , 1853 ( a searchable facsimile at the University of Georgia Libraries ; DjVu & layered PDF format ) Pictures and stories from Uncle Tom 's Cabin ; `` The
purpose of the editor of this little work , has been to adapt it for the juvenile family circle . The verses have accordingly been written by the authoress for
the capacity of the youngest readers ... '' 1853 ( a searchable facsimile at the University of Georgia Libraries ; DjVu & layered PDF format ) Uncle Tom 's
Cabin at Project Gutenberg Uncle Tom 's Cabin , available at Internet Archive . Scanned , illustrated original editions .
</item 5>

<item 6>
Uncle Tom's Cabin
Uncle Tom 's Cabin - wikipedia Uncle Tom 's Cabin Jump to : navigation , search This article is about the mid-19th century novel . For other uses , see Uncle
Tom 's Cabin ( disambiguation ) . Uncle Tom 's Cabin Uncle Tom 's Cabin , Boston edition Author Harriet Beecher Stowe Original title Uncle Tom 's Cabin ; or ,
Life Among the Lowly Illustrator Hammatt Billings ( 1st edition ) Country United States Language English Genre Novel Published Serialized in The National Era
for ten months , beginning with the June 5 , 1851 issue . Published as a book in two volumes on March 20 , 1852 , John P. Jewett and Company .
</item 6>

<item 7>
Uncle Tom's Cabin
The book was translated into all major languages , and in the United States it became the second best - selling book after the Bible . A number of the early
editions carried an introduction by Rev James Sherman , a Congregational minister in London noted for his abolitionist views . Uncle Tom 's Cabin sold equally
well in Britain , with the first London edition appearing in May 1852 and selling 200,000 copies . In a few years over 1.5 million copies of the book were in
circulation in Britain , although most of these were infringing copies ( a similar situation occurred in the United States ) . Plot Eliza escapes with her son ,
Tom sold `` down the River '' Full - page illustration by Hammatt Billings for Uncle Tom 's Cabin depicts Eliza telling Uncle Tom that he has been sold and she
is running away to save her child ( first edition : Boston : John P. Jewett and Company , 1852 ) . The book opens with a Kentucky farmer named Arthur Shelby
facing the loss of his farm because of debts .
</item 7>

<item 8>
Uncle Tom's Cabin
Stowe mentioned a number of the inspirations and sources for her novel in A Key to Uncle Tom 's Cabin ( 1853 ) . This non-fiction book was intended to verify
Stowe 's claims about slavery . However , later research indicated that Stowe did not read many of the book 's cited works until after she had published her
novel . Publication The National Era , June 5 , 1851 Uncle Tom 's Cabin first appeared as a 40 - week serial in The National Era , an abolitionist periodical ,
starting with the June 5 , 1851 , issue . It was originally intended as a shorter narrative that would run for only a few weeks . Stowe expanded the story
significantly , however , and it was instantly popular , such that several protests were sent to the Era office when she missed an issue . Because of the story
's popularity , the publisher John P. Jewett contacted Stowe about turning the serial into a book . While Stowe questioned if anyone would read Uncle Tom 's
Cabin in book form , she eventually consented to the request .
</item 8>

<item 9>
Uncle Tom's Cabin
Convinced the book would be popular , Jewett made the unusual decision ( for the time ) to have six full - page illustrations by Hammatt Billings engraved for
the first printing . Published in book form on March 20 , 1852 , the novel sold 3,000 copies on that day alone , and soon sold out its complete print run . A
number of other editions were soon printed ( including a deluxe edition in 1853 , featuring 117 illustrations by Billings ) . In the first year of publication ,
300,000 copies of Uncle Tom 's Cabin were sold . At that point , however , `` demand came to an unexpected halt ... No more copies were produced for many years
, and if , as is claimed , Abraham Lincoln greeted Stowe in 1862 as ' the little woman who wrote the book that made this great war , ' the work had effectively
been out of print for many years . '' Jewett went out of business , and it was not until Ticknor and Fields put the work back in print in November 1862 that
demand began again to increase .
</item 9>

<item 10>
Uncle Tom's Cabin
42 . ^ Jump up to : Thomas F. Gossett , `` Review of The Building of Uncle Tom 's Cabin by E. Bruce Kirkham '' , American Literature , Vol. 50 , No. 1 ( March
1978 ) , pp. 123 -- 124 . Jump up ^ Charles Nichols , `` The Origins of Uncle Tom 's Cabin '' , The Phylon Quarterly , Vol. 19 , No. 3 ( 3rd Qtr , 1958 ) , p.
328 . ^ Jump up to : Jane Tompkins , `` Sentimental Power : Uncle Tom 's Cabin and the Politics of Literary History '' Archived December 16 , 2007 , at the
Wayback Machine. , from In Sensational Designs : The Cultural Work of American Fiction , 1790 -- 1860 . New York : Oxford University Press , 1985 , pp. 122 --
146 . Jump up ^ Posner , R. , Public Intellectuals : A Study of Decline , Harvard University Press ( 2002 ) , p. 239 . ISBN 0 - 674 - 00633 - X .
</item 10>
=== END ITEM id=cf0855b09ff6ba3e ===
