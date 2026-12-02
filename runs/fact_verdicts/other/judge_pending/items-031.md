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

=== ITEM id=ad74220d0ad81595 ===
Gold sentences and facts:
Sentence 0: "Empty Orchestra" is the fourth episode of the third series of the British dark comedy anthology television programme "Inside No. 9".
  Fact 0.0: 'Empty Orchestra' is the fourth episode of the third series of Inside No. 9.
  Fact 0.1: Inside No. 9 is a British dark comedy anthology television programme.
Sentence 1:  Written by Steve Pemberton and Reece Shearsmith and directed by Guillem Morales, the episode first aired on 7 March 2017, on BBC 2.
  Fact 1.0: 'Empty Orchestra' was written by Steve Pemberton.
  Fact 1.1: 'Empty Orchestra' was written by Reece Shearsmith.
  Fact 1.2: 'Empty Orchestra' was directed by Guillem Morales.
  Fact 1.3: 'Empty Orchestra' first aired on 7 March 2017.
  Fact 1.4: 'Empty Orchestra' first aired on BBC 2.
Sentence 2:  The episode is set in a karaoke booth, and follows a group of work colleagues—Greg (Shearsmith), Fran (Sarah Hadland), Connie (Tamzin Outhwaite), Janet (Emily Howlett) and Duane (Javone Prince)—celebrating the promotion of Roger (Pemberton).
  Fact 2.0: The episode 'Empty Orchestra' is set in a karaoke booth.
  Fact 2.1: The episode 'Empty Orchestra' follows a group of work colleagues.
  Fact 2.2: The work colleague Greg is shown as Shearsmith.
  Fact 2.3: The work colleague Fran is shown as Sarah Hadland.
  Fact 2.4: The work colleague Connie is shown as Tamzin Outhwaite.
  Fact 2.5: The work colleague Janet is shown as Emily Howlett.
  Fact 2.6: The work colleague Duane is shown as Javone Prince.
  Fact 2.7: The colleagues are celebrating the promotion of Roger.
  Fact 2.8: Roger is shown as Pemberton.
Sentence 3:  Since coming to national notice playing Melanie Owen in the BBC One soap opera "EastEnders" from 1998 until 2002, she has since starred in both theatre and television productions, including army series "Red Cap" and crime drama "New Tricks".
  Fact 3.0: The performer described in this sentence came to national notice playing Melanie Owen in the BBC One soap opera EastEnders from 1998 until 2002.
  Fact 3.1: The performer has since starred in theatre productions.
  Fact 3.2: The performer has since starred in television productions.
  Fact 3.3: The performer has starred in the army series Red Cap.
  Fact 3.4: The performer has starred in the crime drama New Tricks.

Retrieved items:
<item 1>
Mark Benton
Mark Benton (born 16 November 1965) is an English actor, known for his roles as Eddie in "Early Doors", Howard in "Northern Lights" and Martin Pond in
"Barbara".

 Benton has also starred in BBC One drama, "Waterloo Road" as maths teacher, Daniel Chalk from 2011 to 2013 and again in 2014.
</item 1>

<item 2>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 2>

<item 3>
Allison Miller
Allison Miller (born September 2, 1985) is an American actress.

 She is best known for playing Michelle Benjamin on the NBC series "Kings", Skye Tate on the Fox series "Terra Nova", and Carrie on the NBC series "Go On".

 She starred as Laura Larson on the Syfy television series "Incorporated".
</item 3>

<item 4>
Radio Cape Cod
Radio Cape Cod is a 2008 film directed and produced by Andrew Silver.

 It stars Tamzin Outhwaite as a radio interviewer coming to terms with the loss of her husband and a new love entering her life.

 She also must cope with her teenage daughter, played by Tamzin Merchant, who is experiencing her first love.

 The film also stars O. T. Fagbenle.

 The film won several festival awards.
</item 4>

<item 5>
Cold Comfort (Inside No. 9)
"Cold Comfort" is the fourth episode of the second series of the British dark comedy anthology television programme "Inside No. 9".

 The episode, which was written and directed by Steve Pemberton and Reece Shearsmith, was first broadcast on 16 April 2015 on BBC Two.

 Most of "Cold Comfort" is composed of a stream from a fixed camera on the desk of Andy, the protagonist, with smaller pictures on the side of the screen, in
the style of a CCTV feed.

 "Cold Comfort" was filmed over two and a half days in Twickenham, and was, like "A Quiet Night In" from "Inside No. 9"'s first series, highly experimental.

 It was Pemberton and Shearsmith's directorial debut.
</item 5>

<item 6>
Melanie Owen
Melanie Jane "Mel" Owen (also Healy and Beale) is a fictional character from the BBC soap opera "EastEnders", played by Tamzin Outhwaite.

 She appeared from 19 October 1998 to 12 April 2002 when Outhwaite opted to leave the role.

 Mel was introduced by executive producer Matthew Robinson and became a prominent character during her tenure in the soap.
</item 6>

<item 7>
Betty Ann Davies
Betty Ann Davies (24 December 1910 – 14 May 1955) was a British stage and film actress active from the 1920s to the 1950s.

 She died young in 1955 aged 44 following an operation.

 Miss Davies made her first stage appearance at the Palladium in a revue in 1924.

 The following year she joined Cochran's Young Ladies in revues such as "One Dam Thing After Another" and "This Year of Grace".

 Betty Ann Davies enjoyed a long and distinguished West End career which included "The Good Companions" 1934, "Morning Star" 1942, and "Blithe Spirit" 1943.

 Her outstanding stage triumph was in the role of Blanche du Bois, which she took over from Vivien Leigh, in the original West End production of " A Streetcar
Named Desire".

 Miss Davis appeared in 38 films, and was active in TV at the time of her death.

 She left one son Brook Blackford.
</item 7>

<item 8>
Paradox (TV series)
Paradox is a 2009 British science fiction police drama, starring Tamzin Outhwaite as Detective Inspector Rebecca Flint.

 Written by Lizzie Mickery and produced by Clerkenwell Films for the BBC, it was filmed and set in Manchester, England.
</item 8>

<item 9>
Vital Signs (TV series)
Vital Signs is a British television drama series airing on ITV from 2006.

 It stars Tamzin Outhwaite as a supermarket check-out operator who decides to become a doctor.

 The series co-stars William Beck, Fraser Ayres, Eve Best, Claudie Blakley, Lucinda Dryzek, Beth Goddard, Alfie Hunter, Brooke Kinsella, Harry Lloyd, Peter Rnic
and Steven Waddington.

 The filming of the show is based in numerous London hospitals and medical schools; predominantly the show has been shot in St George's Hospital and Medical
School.
</item 9>

<item 10>
Helen Atkinson-Wood
Helen Atkinson-Wood (born 14 March 1955) is an English actress and comedian born in Cheadle Hulme, Cheshire.
</item 10>

<item 11>
Tamzin Outhwaite
Tamzin Maria Outhwaite ( ; born 5 November 1970) is a British actress from London.

 Since coming to national notice playing Melanie Owen in the BBC One soap opera "EastEnders" from 1998 until 2002, she has since starred in both theatre and
television productions, including army series "Red Cap" and crime drama "New Tricks".
</item 11>

<item 12>
John Altman (actor)
John Clarkson Stewart (born 2 March 1952), known as John Altman, is an English actor and singer, perhaps best known for playing "Nasty" Nick Cotton in the
popular BBC soap opera "EastEnders".

 He was among the show's original cast members appearing in the very first episode in February 1985 and appeared on the show on and off as a recurring
character.

 His character was killed off in the 30th anniversary episode of the show which aired in February 2015.

 Altman has also appeared in several other television series and appeared in many stage productions.

 In 2010 he became the new frontman of the band Heavy Metal Kids following the death of former frontman Gary Holton in 1985.
</item 12>

<item 13>
Amy O'Neill
Amy O'Neill (born July 8, 1971) is an American performer and former actress.

 After appearing in several sitcoms and starring as Molly Stark on "The Young and the Restless" in 1986, she was cast in her notable role as Amy Szalinski in
the 1989 Disney film, "Honey, I Shrunk the Kids", for which she was nominated for a Young Artist Award.

 She reprised her role as Amy Szalinski in the 1992 sequel, "Honey, I Blew Up the Kid" and appeared as Lisa Barnes in "Where's Rodney?

".
</item 13>

<item 14>
Glenn Quinn
Glenn Martin Christopher Francis Quinn (May 28, 1970 – December 3, 2002) was an Irish actor in television and film, known for playing Mark Healy in the American
sitcom "Roseanne", and Doyle, a half-demon, on "Angel", a spin-off series of "Buffy the Vampire Slayer".
</item 14>

<item 15>
Rachelle Beinart
Rachelle Amy Beinart (born 29 September 1984) is a British actress and stunt performer.

 She is a member of the "Game of Thrones" stunt teams that won two Screen Actors Guild Awards, and has done stunt performances for films including "Rogue One".

 She has also acted in preschool children's shows as a suit actor, including the reboot of "Teletubbies".
</item 15>

<item 16>
Out of Control (2002 film)
Out of Control is a 2002 British television film written and directed for BBC by Dominic Savage.

 It stars Tamzin Outhwaite as Shelley Richards, an impoverished single mother whose son, Dean (Danny Young), is involved in a string of crimes that lead to his
incarceration in a young offenders institute (YOI).

 David Morrissey plays prison warden Mike, who tries to keep Dean out of trouble but has difficultly watching him all the time.

 After continuous bullying at the YOI, Dean is no longer able to cope and makes a fatal decision.

 It is the third in a loose trilogy of films by Savage about social deprivation, following "Nice Girl" (2000) and "When I Was Twelve" (2001).
</item 16>

<item 17>
Kate Winslet filmography
Kate Winslet is a British actress and singer who has appeared in numerous films and television series.

 Her film debut was as Juliet Hulme in the 1994 film "Heavenly Creatures".

 She went on to appear in the later 1990s films "Sense and Sensibility" as Marianne Dashwood (1995), which earned her a nomination for the Academy Award for
Best Supporting Actress, "Jude" as Sue Bridehead (1996), "Hamlet" as Ophelia (1996) and "Titanic" as Rose DeWitt Bukater (1997).

 For her role in "Titanic", it earned her Best Actress nominations for an Academy Award, Golden Globe and Screen Actors Guild Award.
</item 17>

<item 18>
Rebecca Forstadt
Rebecca Lynn Forstadt (born December 16, 1953), also known as Reba West, is an American voice actress, best known for playing young female roles in various
animated series.

 After studying theater at Orange Coast College, in Costa Mesa, California, Forstadt began her acting career by working at Knott's Berry Farm's Bird Cage
Theater, performing melodramas, often as the damsel in distress character.

 Later, she went to Hollywood where she worked as a wardrobe mistress on such television shows as "The White Shadow" and "Hill Street Blues", as well as for the
film "S.O.B.".

 She also spent several years doing live theater in the Los Angeles area.

 Most notably, she won some recognition for her portrayal of the character Josette in the world premiere of Eugène Ionesco's "Tales for People Under 3 Years of
Age" at the Stages Theatre Center in 1982.

 She starred in several low-budget movies such as "Mugsy's Girls", with Ruth Gordon and Laura Branigan, and "Round Numbers" with Kate Mulgrew, Samantha Eggar,
and Shani Wallis.
</item 18>

<item 19>
Empty Orchestra
"Empty Orchestra" is the fourth episode of the third series of the British dark comedy anthology television programme "Inside No. 9".

 Written by Steve Pemberton and Reece Shearsmith and directed by Guillem Morales, the episode first aired on 7 March 2017, on BBC 2.

 The episode is set in a karaoke booth, and follows a group of work colleagues—Greg (Shearsmith), Fran (Sarah Hadland), Connie (Tamzin Outhwaite), Janet (Emily
Howlett) and Duane (Javone Prince)—celebrating the promotion of Roger (Pemberton).

 Rebekah Hinds also stars.
</item 19>

<item 20>
Dominic West
Dominic Gerard Francis Eagleton West (born 15 October 1969) is an English actor, director, and musician.

 He is best known for playing Jimmy McNulty in "The Wire", and won the British Academy Television Award for Best Actor at the 2012 British Academy Television
Awards for portraying serial killer Fred West in "Appropriate Adult".

 He stars as Noah Solloway on the Showtime drama series "The Affair", for which he has received a Golden Globe nomination.
</item 20>
=== END ITEM id=ad74220d0ad81595 ===

=== ITEM id=fc06df997d36d41a ===
Gold sentences and facts:
Sentence 0: As a young woman , Rogue permanently absorbed the superhuman powers and the psyche of Carol Danvers , the original Ms. Marvel . This provided her with superhuman strength , stamina , durability , reflexes , speed and a 7th sense . She was able to repel bullets and fly at sub-sonic speeds , much like Ms. Marvel could . In addition , she possessed an amalgamated mutant human / Kree physiology that rendered her resistant to most toxins and poisons , with the added effect of making her virtually invulnerable .
  Fact 0.0: Rogue, as a young woman, permanently absorbed the superhuman powers of Carol Danvers.
  Fact 0.1: Rogue, as a young woman, permanently absorbed the psyche of Carol Danvers.
  Fact 0.2: Carol Danvers is the original Ms. Marvel.
  Fact 0.3: Rogue's absorption gave Rogue superhuman strength.
  Fact 0.4: Rogue's absorption gave Rogue superhuman stamina.
  Fact 0.5: Rogue's absorption gave Rogue superhuman durability.
  Fact 0.6: Rogue's absorption gave Rogue superhuman reflexes.
  Fact 0.7: Rogue's absorption gave Rogue superhuman speed.
  Fact 0.8: Rogue's absorption gave Rogue a 7th sense.
  Fact 0.9: Rogue was able to repel bullets.
  Fact 0.10: Rogue was able to fly at sub-sonic speeds.
  Fact 0.11: Rogue's ability to fly at sub-sonic speeds was much like Ms. Marvel's.
  Fact 0.12: Rogue possessed an amalgamated mutant human/Kree physiology.
  Fact 0.13: Rogue's amalgamated mutant human/Kree physiology made Rogue resistant to most toxins.
  Fact 0.14: Rogue's amalgamated mutant human/Kree physiology made Rogue resistant to most poisons.
  Fact 0.15: The added effect of Rogue's amalgamated physiology was that Rogue was virtually invulnerable.

Retrieved items:
<item 1>
Rogue (comics)
Z'Cann uses her telepathy to amplify Rogue 's capacity to assimilate memories , causing her powers to mutate . Henceforth , Rogue is able to `` recall ''
previously absorbed powers , but also finds it increasingly difficult to control which powers manifest when , typically possessing Wolverine 's healing factor
and claws , and Cyclops ' optic blasts along with her usual strength . X-Treme X-Men team ( edit ) Rogue was part of the X-Treme X-Men team led by Storm . The
team 's first mission was in search of Destiny 's Diaries ( which prophesied future events ) . During an invasion of Khan ( an alien conqueror from another
dimension ) of the island nation of Madripoor , Rogue requested that Sage use her power of jump - starting abilities to evolve Rogue to a point where she could
control all of the various powers that she has ever imprinted . Sage agreed , and Rogue became a one - woman army , able to use the powers of anyone she had
absorbed in the past all at once . During Khan 's invasion , Rogue was also confronted by Vargas who was said to be `` a new species altogether '' .
</item 1>

<item 2>
Rogue (comics)
Her visual cue is often the white streak that runs through her hair . Contents ( hide ) 1 Publication history 2 Fictional character biography 2.1 Early life 2.2
Brotherhood of Evil Mutants 2.3 X-Men 2.4 Return 2.5 X-Treme X-Men team 2.6 Back to the X-Men 2.7 Blood of Apocalypse 2.8 Endangered Species : Rogue 's X-Men
2.9 Messiah Complex 2.10 Being cured 2.11 Utopia 2.12 Nation - X 2.13 Necrosha 2.14 Post-Siege 2.15 Second Coming 2.16 Post `` Age of X '' 2.17 Avengers vs.
X-Men 2.18 Uncanny Avengers 2.19 X-Men ( Volume 4 ) 2.20 AXIS and return to Uncanny Avengers 2.21 All - New , All - Different Marvel 3 Powers and abilities 3.1
Mutant powers 3.2 Fully developed mutant abilities 3.3 Ms.
</item 2>

<item 3>
Rogue (comics)
Over time , Rogue 's own abilities returned , although exactly how and when was never revealed or discussed . However , she no longer possessed the abilities
she had absorbed from Ms. Marvel . Rogue and Gambit were both put on Havok 's team and participated in various missions . As described in her own miniseries ,
Rogue then traveled down south to save a young mutant girl from her powers . While there , she met Campbell St. Ange , a young man who was immune to Rogue 's
lethal touch . Also while there , Rogue forcibly absorbed knowledge from her Aunt Carrie that explained that Rogue 's mother had traveled to the Far Banks , a
dream - realm , to stop her father from getting there himself . Rogue encountered the incorporeal spirit of her mother therein , and absorbed her memories .
After the reunion , her mother 's trapped spirit could finally move on . Rogue subsequently went back to her Aunt Carrie and made amends with her .
</item 3>

<item 4>
Rogue (comics)
Marvel personality could , they can occasionally make their presences known . Fully developed mutant abilities ( edit ) Following the conclusion of Messiah
Complex , Rogue 's slate was wiped clean . The mutant baby 's touch mysteriously erased all of the previous memories and abilities Rogue had absorbed ,
including those of the Hecatomb . It also cured her of the Strain 88 virus . Rogue 's touch now simply steals the memories and abilities of individuals with
whom she comes in direct skin - to - skin contact . The longer the contact , the longer Rogue retains the absorbed information , powers , and also the abilities
of the individuals she absorbs . She can now control her powers , making her touch lethal -- or non-lethal -- at will . Following the events of X-Men : Legacy ,
Rogue appears to be able to activate her powers at will , as opposed to them being constantly active , as demonstrated when she kisses Gambit without incident .
Her inability to control her powers stemmed from mental blocks within her mind which formed each time she used her abilities , crippling the development of her
powers from their nascent stage . When Professor Xavier removes the blocks , her powers are allowed to develop normally .
</item 4>

<item 5>
Rogue (comics)
She is also depicted as suffering side - effects from the mass terrigenesis , requiring regular injections to stop herself becoming ill or dying . When various
Avengers are brainwashed into civilian lives in the community of Pleasant Hill -- a S.H.I.E.L.D. project to ' reprogram ' supervillains into regular civilians
using fragments of a Cosmic Cube that has since gained sentience -- Rogue 's new identity of Claire sees through the deception thanks to telepathic training
provided by Professor X , allowing her mind to plant various clues that lead her to the rest of the team . Later on , the Red Skull attempts to mount a new
attack on the team , but Deadpool is able to resist the telepathic attack long enough to get Magneto 's old helmet on Rogue so that she can resist the Skull 's
telepathy . Rogue subsequently takes the Skull to a new facility where Beast is able to extract the uniquely Xavier elements from the Skull 's brain , depriving
him of Xavier 's telepathy , while Rogue and Johnny Storm incinerate the brain . Powers and abilities ( edit ) This section relies too much on references to
primary sources .
</item 5>

<item 6>
Rogue (comics)
Powers and abilities ( edit ) This section relies too much on references to primary sources . Please improve this section by adding secondary or tertiary
sources . ( March 2015 ) ( Learn how and when to remove this template message ) This section describes a work or element of fiction in a primarily in - universe
style . Please help rewrite it to explain the fiction more clearly and provide non-fictional perspective . ( March 2015 ) ( Learn how and when to remove this
template message ) Due to the nature of her unique mutant powers , Rogue has had several different abilities over the decades . Mutant powers ( edit ) Cover art
of Rogue vol. 3 , # 3 ( September 2004 ) ; art by Rodolfo Migliari . Rogue possesses the mutant ability to absorb the psyche and abilities of another human
being ( or members of some sapient alien races ) through skin contact . Rogue can absorb the memories , knowledge , talents , personality and physical abilities
( whether superhuman or not ) of the person she touches , as well as occasionally duplicating in herself physical characteristics of her victim .
</item 6>

<item 7>
Rogue (comics)
She possesses superhuman strength sufficient enough to lift well over 100 tons , as well as some degree of superhuman speed , agility , and reflexes . In
addition , Rogue is virtually invulnerable to damage and is capable of flying at high speeds . Rogue 's eyes glow in darkness and her vision extends somewhat
into the infrared spectrum , allowing her to see in the dark . Her new ionic physiology also grants her a form of immortality , protecting her from age and
disease . Natural skills ( edit ) Rogue has shown a fair knowledge of unarmed combat when in a position where she has to fight in situations where she can not
simply use her powers to knock her foe out . She has also received a degree of training from Professor X to protect herself against even subtle telepathic
attacks , this training allowing her to escape Kobik 's reprogramming of various Avengers and villains to reassemble her teammates against this new threat when
even experienced telepaths like Cable were trapped in the illusion . Rogue 's real name ( edit ) In the Going Rogue arc of her 2004 ongoing series , Rogue 's
real name is finally established as Anna Marie .
</item 7>

<item 8>
Rogue (comics)
She also still possessed a `` fluid genome '' that enabled Sage to use her as a conduit through which to channel the mutant powers of the X-Treme X-Men team in
a fight against Bogan . Sunfire powers ( edit ) In the short - lived volume three of her self - entitield series ( 2004 -- 2005 ) , Rogue absorbed a large
portion of the mutant Sunfire 's solar - absorption based powers . In addition to her own natural mutant abilities Rogue could then project intense heat and
flame , envelop her body in a fiery aura , fly by focusing her power downwards in a tight stream to propel her like a rocket , focus her power inward to
increase her strength ( though not at her Ms. Marvel levels ) , exercise immunity to heat and radiation , and see the infra - red spectrum . Rogue was
eventually purged of these abilities when she came into contact with Hope Summers . Wonder Man powers ( edit ) Rogue currently possesses Wonder Man 's essence ,
including his powers and psyche . Her organic tissues have been permeated with ionic energy , granting her an array of superhuman abilities .
</item 8>

<item 9>
Rogue (comics)
She regretted her decisions there , telling Mystique that she really had not moved on . It was at that point that Cody Robbins appeared before Rogue , repeating
his greeting from the night her powers manifested . Rogue just stared at him in shock . Eventually the Professor , Gambit , and a group of Shi'ar pirates
managed to shut down Danger . However , the Professor reactivated her and she defeated the pirates in turn . After this , it was revealed that Rogue 's powers
never truly developed past their initial `` nascent '' stage , which was the reason why her powers never functioned properly . The Professor , now aware of this
fact , used his telepathy to tear down the mental walls that kept Rogue 's powers from developing ( the walls were created as a side effect every time she
absorbed other people starting with Cody , and even more so with Ms. Marvel ) , and removed the mental echo of Mystique . Finally , Rogue kissed Gambit , with
no ill side effect , revealing that she was finally in control of her absorption power .
</item 9>

<item 10>
Rogue (comics)
Having for the moment absorbed some of Ares ' power she easily dispatches a small group of H.A.M.M.E.R. agents with superhuman strength and proceeds to steal
their tank , along with Gambit and Danger , in order to find the rest of the students . Rogue finds Trance as her powers are flaring out of control creating
powerful uncontrollable bio-electric blasts . Rogue tries to help calm Trance and help her gain control when Ms. Marvel appears . After taking out Gambit and
Danger , Rogue and Ms. Marvel fight ; Rogue is losing until Trance regains control and jumps in to help Rogue . Trance learns that her astral form is able to
punch Ms. Marvel when they are both intangible . After Gambit stuns Ms. Marvel , they teleport back to base where Trance receives medical attention . Nation - X
( edit ) As Utopia has become a safe haven for mutants , the entire population had to be on high alert following an attack on the X-Men by Emplate , who feeds
on mutant bone marrow for sustenance .
</item 10>

<item 11>
Rogue (comics)
When Professor Xavier removes the blocks , her powers are allowed to develop normally . With this new control , Rogue demonstrates the ability to absorb and
collectively utilize all the powers of the New X-Men , in order to defeat a rogue Predator X , with no apparent harm to either them or herself . Her power also
affects aliens , such as when she was transferred to a planet in another dimension by Magik , and one of the aliens involuntarily touches her and she gains the
ability to communicate in their language , along with their knowledge . She later uses a more lethal version of her powers against the Avengers during her fight
with them , even making Falcon and She - Hulk immediately unconscious without any negative feedback on her physical self ( besides She - Hulk 's green skin )
but she can not control the minds of the ones she absorbs . She absorbs their powers and renders them unconscious for a long time . The new twist in Rogue 's
powers consists of prompting her victims of her skin - to - skin contact , for a consent on the process .
</item 11>

<item 12>
Rogue (comics)
Marvel fought the transfer process , which Rogue attested to sometime after the incident occurred . Most often this process happens instantly when Rogue touches
someone , but certain extraordinarily powerful beings have proven resistant to Rogue 's power , and she may only share part of their memories and power , as was
the case when Rogue once attempted to absorb power from the alien Magus . However , in the process of doing so she gained an immunity to the Technarch transmode
virus . After coming into contact with the supervillain Pandemic , Rogue 's powers were upgraded for a brief time into an instant death touch . Using her
upgraded powers , Rogue absorbed the Hecatomb and the psyches within it , putting her into a coma . As Rogue is absorbing the total psyche of a person , there
is a risk of a personality overwhelming her and taking control of her body . It has also been shown that even though the memories she has absorbed eventually
fade when a psyche returns to its body , remnants , or `` echoes '' , of the personalities of victims whose memories she has absorbed remain buried in her
subconscious indefinitely , and while there is little to no risk of those personalities overwhelming her like the Ms.
</item 12>

<item 13>
Rogue (comics)
She battles the Avengers using her newly acquired powers . While at the Pentagon , she literally bumps into Carol Danvers , leading into a fight with Storm and
Wolverine of the X-Men . Though Rogue proves more than a match for them , the three of them escape the Pentagon . Later , with Mystique and Destiny , Rogue
attacks Angel and Dazzler , but is overpowered by Dazzler . Rogue develops a grudge against Dazzler for her controllable mutation and her relationship with
Angel of the X-Men . Rogue is defeated by Dazzler a few times before Dazzler is publicly revealed to be a mutant and goes into hiding . Sometime after this ,
Rogue , Mystique and Destiny encountered the half - human , half Dire Wraith entity called Hybrid , with whom the three formed an alliance with against the
Spaceknight , Rom . However , when Rogue seized an opportunity to use her power on him , she experienced both his loneliness and his nobility . This moment had
a profound effect on her and served as a crucial turning point in her life .
</item 13>

<item 14>
Rogue (comics)
Helicarrier to rescue Rossi . Her natural persona begins fighting to regain control , and for several minutes Rogue rapidly switches back and forth between the
two personalities . Though she ultimately regains control , the incident leaves the Anna Marie persona wracked with guilt over what she did to Carol Danvers .
To defeat the Adversary , the X-Men's physical and spiritual essences are used as fuel for Forge 's energy star , which closes the doorway to the Adversary 's
plane of existence . Roma , a prisoner of the Adversary and guardian of the multiverse , recreates the fallen X-Men from scratch , making her own minor
alterations . Now invisible to cameras and all forms of detection equipment , the X-Men resettle to Australia , defeating the Reavers and claiming their base in
the Outback as a new base of operations . The X-Men use their new status to attack anti-mutant threats around the world . The island nation of Genosha 's super
powered agents , the Press Gang , capture Rogue and Wolverine , and Wipeout fully cancels their abilities . Rogue is then sexually molested by her guards .
</item 14>

<item 15>
Rogue (comics)
Marvel powers 3.4 X-Treme abilities 3.5 Powerless 3.6 Sunfire powers 3.7 Wonder Man powers 3.8 Natural skills 4 Rogue 's real name 5 Collected editions 6 Other
versions 7 In other media 8 References 9 External links Publication history ( edit ) Rogue was first slated to appear in Ms. Marvel # 25 ( 1979 ) ( and artwork
for the first half of the story was completed ) , but the book 's abrupt cancellation left her original introduction story unpublished for over a decade ,
before it was printed in Marvel Super Heroes # 11 in 1992 . Rogue 's first published appearance was in Avengers Annual # 10 ( 1981 ) . She made her first X-Book
appearance in Uncanny X-Men # 158 ( 1982 ) and joined the X-Men in Uncanny X-Men # 171 ( 1983 ) . Rogue has also had two miniseries and one ongoing title .
Rogue 's real name and early history were not revealed until more than 20 years after her introduction .
</item 15>

<item 16>
Rogue (comics)
1 Howard Mackie Vol. 2 Fiona Avery Vol. 3 Robert Rodi ( # 1 -- 6 ) Tony Bedard ( # 7 -- 12 ) Penciller ( s ) Vol. 1 Mike Wieringo Vol. 2 Aaron Lopresti Vol. 3
Cliff Richards ( # 1 -- 6 ) Karl Moline ( # 7 -- 12 ) Inker ( s ) Vol. 1 Terry Austin Vol. 2 Randy Emberlin Vol. 3 Norm Rapmund ( # 1 -- 6 ) Rogue is a
fictional superhero appearing in American comic books published by Marvel Comics , commonly in association with the X-Men . The character debuted in Avengers
Annual # 10 ( November 1981 ) as a villain , but then soon after she joined the X-Men . Rogue is part of a subspecies of humans called mutants , who are born
with superhuman abilities . Rogue has the involuntary ability to absorb and sometimes also remove the memories , physical strength , and superpowers of anyone
she touches . Therefore , Rogue considers her powers to be a curse .
</item 16>

<item 17>
Rogue (comics)
Through meditation , Rogue learned how to suppress the random manifestations of most of these abilities , but found herself with a new ' default ' state for a
time , where she possessed Wolverine 's claws and healing factor , Cyclops ' optic blasts - requiring her to wear ruby quartz glasses - while also still
retaining her mutant and Ms. Marvel powers . Later , Sage used her own mutant abilities to ' jump - start ' Rogue 's power , giving her the control to manifest
any ability she had ever absorbed , whenever she wished to . It is generally accepted that after regaining her abilities after X-Treme X-Men , she has lost this
ability . Though Z'Cann was a telepath , Rogue never displayed this power ( though she did manifest telepathy , it was with the Phoenix energy form , so it was
most likely an echo of Jean Grey 's powers ) . Powerless ( edit ) For a time Rogue lost all of her powers , including her original mutant ones , after she was
fatally injured in a fight with the mysterious warrior Vargas . During this period , she displayed exceptional fighting skills and agility , though it was said
these were not superhuman in nature .
</item 17>

<item 18>
Rogue (comics)
Ms. Marvel powers ( edit ) As a young woman , Rogue permanently absorbed the superhuman powers and the psyche of Carol Danvers , the original Ms. Marvel . This
provided her with superhuman strength , stamina , durability , reflexes , speed and a 7th sense . She was able to repel bullets and fly at sub-sonic speeds ,
much like Ms. Marvel could . In addition , she possessed an amalgamated mutant human / Kree physiology that rendered her resistant to most toxins and poisons ,
with the added effect of making her virtually invulnerable . Rogue on the cover of Rogue vol 3 # 7 ( March 2005 ) ; art by Frank G. D'Armata , Scot Eaton , and
Don Hillsman Rogue also gained a precognitive `` seventh sense '' that enables her to predict an enemy 's move subconsciously during battle . She used this
ability to predict where Nightcrawler would teleport and from which direction Magus of the Technarchy would attack . This ability was not always reliable ,
however , and would randomly and sporadically activate .
</item 18>

<item 19>
Rogue (comics)
Therefore , Rogue considers her powers to be a curse . For most of her life , she limited her physical contact with others , including her on - off love
interest , Gambit . However , after many years , Rogue finally gained full control over her mutant ability . Hailing from the fictional Caldecott County ,
Mississippi , Rogue is the X-Men's self - described southern belle . A runaway , she was adopted by Mystique of the Brotherhood of Evil Mutants and grew up as a
villain . After Rogue permanently absorbs Ms. Marvel 's psyche and Kree powers , she reforms and turns to the X-Men , fearing for her sanity . Rogue 's real
name and early history were not revealed until nearly 20 years after her introduction . Until the back story provided by Robert Rodi in the ongoing Rogue series
, which began in September 2004 , Rogue 's background was only hinted at . Her name was revealed as Anna Marie , although her surname is still unknown . She has
sometimes adopted the name Raven , which is the first name of her foster mother , Mystique .
</item 19>

<item 20>
Rogue (comics)
This ability was not always reliable , however , and would randomly and sporadically activate . When she possessed Carol Danvers ' psyche , her `` double ''
consciousness made her highly resistant to telepathic probes , even those of Charles Xavier , which was said to have been a byproduct of two minds existing in
one body and / or Carol Danvers ' Kree physiology . The Ms. Marvel psyche was eventually torn out of Rogue in a subsequent issue , and it was destroyed by
Magneto . X-Treme abilities ( edit ) During the Maximum Security miniseries , Rogue absorbed an injured Cadre K girl named Z'Cann . The girl held on longer than
necessary , using her mind control to boost the process and because of this ( perhaps because she had absorbed a fluid Skrull physiology ) Rogue mutated further
, gaining the ability to ' recall ' the powers of anyone she had ever absorbed before , though she could not control when or which of these powers surfaced .
For a short time Rogue also had a Skrull appearance , scanned as though she had Skrull DNA , and had their shapeshifting powers , but these soon faded and she
returned to her normal appearance .
</item 20>
=== END ITEM id=fc06df997d36d41a ===

=== ITEM id=0d825dc454ef5050 ===
Gold sentences and facts:
Sentence 0: No . Title Original air date `` The Dark Dream Begins '' `` Kuroki Yume no Hajimari '' ( 黒き 夢 の はじまり ) August 28 , 2016 Elizabeth Liones goes to the Boar Hat , where all her friends are still asleep following the festival . After Elizabeth is greeted by Hawk outside , Meliodas introduces her to a meat pie made with vegetables that looks like Hawk , but it turns out to be unfit for human consumption . Meliodas has the idea of using pork as the main ingredient , which causes Hawk to make haste out of the bar . Meliodas comes up with a contest for his friends , in which he will obey any order for a day from whoever catches Hawk first . However , Hawk manages to outsmart them due to his small size . Hawk returns to the Boar Hat and eats food scraps made by Ban , who is declared the winner as a result . At night , Meliodas takes Elizabeth back to the palace while also assuring that his purpose in life is to protect her . Meliodas then goes to the catacombs to see the Horn of Cernunnos . When the goddess vessel taunts him for his reputation as a demon , Meliodas destroys the Horn of Cernunnos in retaliation . `` Our Fighting Festival '' `` Futari no Ken'ka Matsuri '' ( 二 人 の 喧嘩 祭り ) September 4 , 2016 Ban walks up to a mountaintop to finally settle matters with Meliodas , but the former is surprised to see Elizabeth and Hawk as well as the other members of the Seven Deadly Sins and the Holy Knights as part of an audience . Merlin casts a gigantic cubic barrier around Meliodas and Ban in order for the spectators to safely watch the fight . Meanwhile , King and Hauser have their own fight to win the attention of Diane . Ban initiates a brutal attack on Meliodas that somehow weakens most of the spectators . The fight ends in a stalemate after the two of them exchange rapid punches that cause the barrier to break . They remain friends and head back down to the Boar Hat for a drink . `` In Pursuit of First Love '' `` Hatsukoi o Oikakete '' ( 初恋 を 追いかけ て ) September 11 , 2016 King still hesitates to confess his feelings for Diane . Meanwhile , Diane leaves the Boar Hat and heads to a construction site in town , recalling the devastating collateral damage she caused due to her immense size . The construction workers there apologize to her and thank her for saving the kingdom . When King comes to see Diane , the two decide to play a game of tag across town . Outside a church , a wedding ceremony is interrupted by a demon , in which Diane and King combine their skills in defeating the demon . King asks Diane if she regained her memories , and she answers him with a kiss on his cheek . The moment is ruined when a brick suddenly falls on his head , and he later wakes up next to her , having forgotten what they did during the day . `` The Shape of Love '' `` Ai no Katachi '' ( 愛 の かたち ) September 18 , 2016 Merlin agrees to be a waitress at the Boar Hat , but first she wants Meliodas and Gowther to follow Gilthunder to find out if he is being stalked by someone . Meanwhile , Gilthunder , Hauser and Griamore are each hit with falling debris in the streets , unaware of the situation . Gowther is distracted by a boy named Pelliot , who asks him to retrieve a fat cat off a roof . Since Gowther reminds Pelliot of his mother , who recently passed away , Gowther transforms into Pelliot 's mother for a moment and disappears when Pelliot 's father finds Pelliot . Meliodas finds Gilthunder , Hauser and Griamore at a restaurant , where he purposely spills coffee to expose Vivian , revealed as the stalker . Merlin punishes Vivian by planting a cursed ring on her finger , which will bring pain to her each time the curse is activated , and Merlin explains that the Ten Commandments are the highest class in the demon race . At the Boar Hat , Merlin quits her job as a waitress , while Hawk and Gowther fill in for the position , much to the guys ' dismay .
  Fact 0.0: The episode 'The Dark Dream Begins' (Japanese title 'Kuroki Yume no Hajimari', 黒き 夢 の はじまり) first aired on August 28, 2016.
  Fact 0.1: Elizabeth Liones goes to the Boar Hat, where all her friends are still asleep following the festival.
  Fact 0.2: After Elizabeth is greeted by Hawk outside, Meliodas introduces her to a meat pie made with vegetables that looks like Hawk.
  Fact 0.3: The meat pie made with vegetables turns out to be unfit for human consumption.
  Fact 0.4: Meliodas has the idea of using pork as the main ingredient.
  Fact 0.5: Using pork as the main ingredient causes Hawk to make haste out of the bar.
  Fact 0.6: Meliodas comes up with a contest for his friends.
  Fact 0.7: In the contest, Meliodas will obey any order for a day from whoever catches Hawk first.
  Fact 0.8: Hawk manages to outsmart the contestants due to his small size.
  Fact 0.9: Hawk returns to the Boar Hat and eats food scraps made by Ban.
  Fact 0.10: Ban is declared the winner as a result.
  Fact 0.11: At night, Meliodas takes Elizabeth back to the palace.
  Fact 0.12: Meliodas assures Elizabeth that his purpose in life is to protect her.
  Fact 0.13: Meliodas then goes to the catacombs to see the Horn of Cernunnos.
  Fact 0.14: When the goddess vessel taunts Meliodas for his reputation as a demon, Meliodas destroys the Horn of Cernunnos in retaliation.
  Fact 0.15: The episode 'Our Fighting Festival' (Japanese title 'Futari no Ken'ka Matsuri', 二 人 の 喧嘩 祭り) first aired on September 4, 2016.
  Fact 0.16: Ban walks up to a mountaintop to finally settle matters with Meliodas.
  Fact 0.17: Ban is surprised to see Elizabeth and Hawk as well as the other members of the Seven Deadly Sins and the Holy Knights as part of an audience.
  Fact 0.18: Merlin casts a gigantic cubic barrier around Meliodas and Ban so the spectators can safely watch the fight.
  Fact 0.19: King and Hauser have their own fight to win the attention of Diane, meanwhile.
  Fact 0.20: Ban initiates a brutal attack on Meliodas that somehow weakens most of the spectators.
  Fact 0.21: The fight ends in a stalemate after the two of them exchange rapid punches that cause the barrier to break.
  Fact 0.22: Meliodas and Ban remain friends and head back down to the Boar Hat for a drink.
  Fact 0.23: The episode 'In Pursuit of First Love' (Japanese title 'Hatsukoi o Oikakete', 初恋 を 追いかけ て) first aired on September 11, 2016.
  Fact 0.24: King still hesitates to confess his feelings for Diane.
  Fact 0.25: Diane leaves the Boar Hat and heads to a construction site in town.
  Fact 0.26: Diane recalls the devastating collateral damage she caused due to her immense size.
  Fact 0.27: The construction workers at the site apologize to Diane and thank her for saving the kingdom.
  Fact 0.28: When King comes to see Diane, the two decide to play a game of tag across town.
  Fact 0.29: Outside a church, a wedding ceremony is interrupted by a demon.
  Fact 0.30: Diane and King combine their skills in defeating the demon.
  Fact 0.31: King asks Diane if she regained her memories, and she answers him with a kiss on his cheek.
  Fact 0.32: The moment is ruined when a brick suddenly falls on King's head.
  Fact 0.33: King later wakes up next to Diane, having forgotten what they did during the day.
  Fact 0.34: The episode 'The Shape of Love' (Japanese title 'Ai no Katachi', 愛 の かたち) first aired on September 18, 2016.
  Fact 0.35: Merlin agrees to be a waitress at the Boar Hat.
  Fact 0.36: Before taking the waitress job, Merlin wants Meliodas and Gowther to follow Gilthunder to find out if he is being stalked by someone.
  Fact 0.37: Gilthunder, Hauser and Griamore are each hit with falling debris in the streets, unaware of the situation.
  Fact 0.38: Gowther is distracted by a boy named Pelliot, who asks him to retrieve a fat cat off a roof.
  Fact 0.39: Gowther reminds Pelliot of his mother, who recently passed away.
  Fact 0.40: Gowther transforms into Pelliot's mother for a moment.
  Fact 0.41: Gowther disappears when Pelliot's father finds Pelliot.
  Fact 0.42: Meliodas finds Gilthunder, Hauser and Griamore at a restaurant.
  Fact 0.43: Meliodas purposely spills coffee to expose Vivian.
  Fact 0.44: Vivian is revealed as the stalker.
  Fact 0.45: Merlin punishes Vivian by planting a cursed ring on her finger.
  Fact 0.46: The cursed ring will bring pain to Vivian each time the curse is activated.
  Fact 0.47: Merlin explains that the Ten Commandments are the highest class in the demon race.
  Fact 0.48: At the Boar Hat, Merlin quits her job as a waitress.
  Fact 0.49: Hawk and Gowther fill in for the waitress position.
  Fact 0.50: Hawk and Gowther filling in for the waitress position is much to the guys' dismay.

Retrieved items:
<item 1>
List of The Seven Deadly Sins episodes
When Elizabeth calls out for Meliodas , he emerges from within Goddess Amber with a darker side to him . 13 `` The Angel of Destruction '' `` Hakai no Shito ''
( 破壊 の 使徒 ) January 11 , 2015 With his true power finally shown , Meliodas clashes with Helbram , who takes note on how Meliodas hones his dark abilities .
After managing to defeat Meliodas , Helbram steals Meliodas 's sword . Ban takes Elizabeth , Hawk and King to safety , while Diane returns to her normal size
and wields Gideon with attacks that crumble the earth , forcing Helbram to retreat with Guila and Jericho in tow . Elizabeth embraces Meliodas after he is
rescued by Diane , later lamenting the death of Veronica . Ban and King express their motives behind taking back the kingdom . With his sword now stolen ,
Meliodas vows to end the ongoing war once and for all .
</item 1>

<item 2>
List of The Seven Deadly Sins episodes
14 `` A Reader of Books '' `` Hon o Yomu Hito '' ( 本 を 読む ひと ) January 18 , 2015 News about several sightings of an Armor Giant somewhere in Ordan Forest
reaches Helbram , who quickly sends Dawn Roar , an elite group of Holy Knights , to search for the Armor Giant . Meanwhile , Guila visits her younger brother
Zeal , and she later kills three thugs who bullied him for his spare change . Meliodas and his friends split up in the nearby village . Elizabeth and Hawk
encounter a boy named Alan , who is looking for some glue to repair armor . Upon hearing the low growls that echo in the forest , Meliodas , Ban and King find
the Armor Giant being surrounded by Dawn Roar , but Meliodas , Ban and King are no match against Dawn Roar . Just as it seems that the Armor Giant is about to
be slain , Alan intercepts and reveals himself as Gowther , the Goat 's Sin of Lust .
</item 2>

<item 3>
List of The Seven Deadly Sins episodes
15 `` Unholy Knight '' `` Anhōryi Naito '' ( アンホーリィ ・ ナイト ) January 25 , 2015 Gowther gives the head of the Armor Giant to the members of Dawn Roar in order to
convince them to withdraw from battle . However , the demon breaks through the armor and attacks Meliodas , Ban , King and Gowther . Meliodas lowers his guard
upon noticing a Holy Knight merged into the demon 's chest , but Gowther uses his Sacred Treasure , the Twin Bow Herritt , to stop the demon . Meanwhile , Cain
visits Elizabeth in the Boar Hat , where he tells her the story of Liz , a knight from an enemy kingdom who became Meliodas 's past lover after he saved her
from being sentenced to death . Ban gouges out the heart of the Holy Knight , recognized as Guila 's father Dale , yet the demon still remains alive . Elizabeth
rushes to Meliodas and gives him Liz 's sword left behind , which allows him to destroy the demon . It is realized that Dale was one of Hendrickson 's failed
demon experiments .
</item 3>

<item 4>
List of The Seven Deadly Sins episodes
`` Revival of the Demon Clan '' `` Majin - zoku Fukkatsu '' ( 魔神 族 復活 ) January 13 , 2018 After the defeat of demonized Hendrickson , The Seven Deadly Sins are
commended for their bravery and courage by King Bartra . However , just before the ceremony , Ban and King left the group . Earlier , Ban tells Meliodas that he
will leave the group . As Ban leaves the Boar Hat Bar , King sees him and asks where he is going . Ban tells King that he wants to go to the Fairy King Forest .
King then accompanies Ban on their journey . Meanwhile , it reveals that Hendricksen has survived that assault from the Sins and he is shocked upon seeing
Dreyfus alive . Dreyfus then summons the Commandments , ten demonized warriors with the intent of destroying the Sins .
</item 4>

<item 5>
List of The Seven Deadly Sins episodes
The round of the finals is Diane versus Meliodas , while Guila and Jericho are making their way towards Vaizel . 12 `` Bloodcurdling Cannon '' `` Senritsu no
Kanon '' ( 戦慄 の カノン ) December 21 , 2014 Guila and Jericho interrupt the tournament and cause terror upon the merchant town . King subdues Guila and Jericho
after Meliodas and Ban are defeated by them , but King is later overwhelmed by Holy Knight Helbram , who was disguised as tournament referee Love Helm .
Meanwhile , Elizabeth returns to her normal size and stumbles upon her elder sister Veronica Liones , who scolds Elizabeth for being involved with Meliodas .
Veronica then traps Meliodas inside Goddess Amber , a stone specifically made to seal demonic beings . Elizabeth runs away with Meliodas 's sword and Goddess
Amber , while Griamore temporarily restrains Guila and Jericho . Veronica catches up to Elizabeth and shields her from an explosion made by Guila , which causes
Veronica to pass away .
</item 5>

<item 6>
List of The Seven Deadly Sins episodes
Meanwhile , Ban escapes from his cell , but Jericho fails to subdue him . `` Even If You Should Die '' `` Tatoe Anata ga Shindemo '' ( たとえ あなた が 死ん でも )
November 2 , 2014 As Golgius attempts to take Meliodas 's sword , Meliodas awakens with no sign of being poisoned , proceeding to blast an aura that causes
Golgius to flee . Meliodas , Elizabeth and Hawk find Golgius , who stabs Dana through the back and then attacks the three using his power of invisibility . Once
Meliodas forces Golgius to retreat by horse , Meliodas later consoles Elizabeth after she blames herself for the death of Dana , whose daughter Sennett is
imprisoned inside Baste Dungeon . When Meliodas , Elizabeth and Hawk set off to Baste Dungeon , they encounter Diane , who suddenly attacks them after
succumbing to hypnosis by Ruin at the sound of his bell .
</item 6>

<item 7>
List of The Seven Deadly Sins episodes
However , Arthur Pendragon , the young king of Camelot , has approached the south side of the castle with his own army . 17 `` The First Sacrifice '' `` Saisho
no Gisei '' ( 最初 の 犠牲 ) February 8 , 2015 Hendrickson tries to convince Arthur to leave the castle , but to no avail . Instead , Hendrickson escorts Arthur
inside the castle and suddenly engages him in battle . Meanwhile , Elizabeth and Hawk are teleported inside the dungeon of the castle , and they try to find a
way out . Meliodas , Ban and Gowther manage to defeat the army and sneak inside a town of the kingdom , while King summons his black hound Oslow to use its
mouth to teleport Diane inside the castle . However , Diane is attacked by Guila , Jericho , Gilthunder , Hauser , Helbram and Great Holy Knight Dreyfus . Diane
tries to defend herself , but Dreyfus overpowers her with an attack that sends her crashing onto the town streets .
</item 7>

<item 8>
List of The Seven Deadly Sins episodes
Meanwhile , King and Hauser have their own fight to win the attention of Diane . Ban initiates a brutal attack on Meliodas that somehow weakens most of the
spectators . The fight ends in a stalemate after the two of them exchange rapid punches that cause the barrier to break . They remain friends and head back down
to the Boar Hat for a drink . `` In Pursuit of First Love '' `` Hatsukoi o Oikakete '' ( 初恋 を 追いかけ て ) September 11 , 2016 King still hesitates to confess his
feelings for Diane . Meanwhile , Diane leaves the Boar Hat and heads to a construction site in town , recalling the devastating collateral damage she caused due
to her immense size . The construction workers there apologize to her and thank her for saving the kingdom . When King comes to see Diane , the two decide to
play a game of tag across town . Outside a church , a wedding ceremony is interrupted by a demon , in which Diane and King combine their skills in defeating the
demon . King asks Diane if she regained her memories , and she answers him with a kiss on his cheek .
</item 8>

<item 9>
List of The Seven Deadly Sins episodes
As they run away from Diane , involving a pair of shepherds along the way , Meliodas soon succumbs to hypnosis as well and fights Diane . Meanwhile , Ban strips
Jericho of her armor to wear for himself , but is subsequently stabbed in the chest by Jude . 6 `` The Poem of Beginnings '' `` Hajimari no Uta '' ( はじまり の 詩 )
November 9 , 2014 As Meliodas and Diane continue to fight each other under hypnosis , Friesia attacks the young shepherd with her insects . When Elizabeth risks
her life to protect the young shepherd , the latter is revealed to be Ruin . After Elizabeth manages to break off the bell from Ruin 's staff , Meliodas and
Diane regain their senses , soon defeating Ruin and Friesia , respectively . Meanwhile , Ban overpowers Jude and kills him , despite being pierced through the
chest . Meliodas , Elizabeth , Hawk and Diane make it to Baste Dungeon to rescue Sennett , but Meliodas and Ban cause the destruction of the structure during
their happy reunion .
</item 9>

<item 10>
List of The Seven Deadly Sins episodes
The six of them regroup back at Dalmary Town , where Dana , revealed to still be alive , treats them to a meal as a courtesy . Meanwhile , King , the Grizzly 's
Sin of Sloth , is shown to be allied with Gilthunder . 7 `` A Touching Reunion '' `` Kandō no Saikai '' ( 感動 の 再会 ) November 16 , 2014 During a flashback , Ban
seeks for the Fountain of Youth deep inside the Fairy King 's Forest , but he is repeatedly thwarted by Elaine , Holy Maiden of the Fountain of Youth . However
, Elaine realizes that Ban is different from other humans . Ban wants the Fountain of Youth in hopes of gaining something good in his life . In the present ,
Meliodas , Elizabeth , Hawk , Diane and Ban make plans to go to the Capital of the Dead . Ban wanders off in a nearby village and encounters King , in which the
former does not recognize the latter at first . The two start fighting until the others find Ban , causing King to fly away in silence .
</item 10>

<item 11>
List of The Seven Deadly Sins episodes
However , Hawk manages to outsmart them due to his small size . Hawk returns to the Boar Hat and eats food scraps made by Ban , who is declared the winner as a
result . At night , Meliodas takes Elizabeth back to the palace while also assuring that his purpose in life is to protect her . Meliodas then goes to the
catacombs to see the Horn of Cernunnos . When the goddess vessel taunts him for his reputation as a demon , Meliodas destroys the Horn of Cernunnos in
retaliation . `` Our Fighting Festival '' `` Futari no Ken'ka Matsuri '' ( 二 人 の 喧嘩 祭り ) September 4 , 2016 Ban walks up to a mountaintop to finally settle
matters with Meliodas , but the former is surprised to see Elizabeth and Hawk as well as the other members of the Seven Deadly Sins and the Holy Knights as part
of an audience . Merlin casts a gigantic cubic barrier around Meliodas and Ban in order for the spectators to safely watch the fight .
</item 11>

<item 12>
Princess Elizabeth seeks the Seven Deadly Sins to stop Holy Knights who have seized power in Liones. She finds Meliodas, captain of the Sins, and travels with
him and Hawk, recruiting Diane, Ban, King, and Gowther while clashing with Holy Knights. Gowther is revealed as the Armor Giant. After the kingdom returns to
normal, the group sets out to find the final Sin, Escanor. A later special begins with the friends asleep after a festival and Mel
</item 12>

<item 13>
List of The Seven Deadly Sins episodes
Things return to normal inside the kingdom , and a festival is held at night . The next day , Elizabeth joins Meliodas , Hawk , Diane , Ban , King , Gowther and
Merlin in finding the last member of the Seven Deadly Sins , Escanor , the Lion 's Sin of Pride . The Seven Deadly Sins : signs of Holy war ( edit ) No . Title
Original air date `` The Dark Dream Begins '' `` Kuroki Yume no Hajimari '' ( 黒き 夢 の はじまり ) August 28 , 2016 Elizabeth Liones goes to the Boar Hat , where all
her friends are still asleep following the festival . After Elizabeth is greeted by Hawk outside , Meliodas introduces her to a meat pie made with vegetables
that looks like Hawk , but it turns out to be unfit for human consumption . Meliodas has the idea of using pork as the main ingredient , which causes Hawk to
make haste out of the bar . Meliodas comes up with a contest for his friends , in which he will obey any order for a day from whoever catches Hawk first .
</item 13>

<item 14>
List of The Seven Deadly Sins episodes
`` The Sword of the Holy Knight '' `` Seikishi no Ken '' ( 聖 騎士 の 剣 ) October 12 , 2014 Holy Knight Gilthunder plants his sword in the center of a town named
the Bernia Village , thus preventing the town from making the Bernia Ale , the primary source of income . After innumerable unsuccessful attempts by the
villagers to remove the sword , which blocked the water source , Meliodas easily removes the object . A celebration is held at the Boar Hat , and Meliodas is
hailed as a savior of the Bernia Village . Gilthunder , wanting to confirm whether the removal of his sword was an accident or not , throws a spear imbued with
his power towards the town . However , Meliodas easily stops and throws the spear back , destroying Fort Solgales . Meliodas , Elizabeth and Hawk decide to
proceed to the Forest of White Dreams .
</item 14>

<item 15>
List of The Seven Deadly Sins episodes
Title Original air date `` The Seven Deadly Sins '' `` Nanatsu no Taizai '' ( 七 つの 大罪 ) October 5 , 2014 Elizabeth Liones , the third princess of the Kingdom of
Liones , is on a mission to find the Seven Deadly Sins , a group of extremely powerful but dangerous group of Holy Knights who are now wanted criminals for
supposedly betraying the kingdom . She finds Meliodas , the owner of a bar named the Boar Hat , accompanied by his pet companion Hawk , a talking pig . When
attacked by apprentice Holy Knight Twigo , Meliodas quickly overcomes the opponent , but reveals his identity in the process as the Dragon 's Sin of Wrath and
the captain of the Seven Deadly Sins . Meliodas and Hawk join Elizabeth on her journey to find the other Deadly Sins in order to defeat the Holy Knights , who
have orchestrated a coup d'état to overthrow the king .
</item 15>

<item 16>
List of The Seven Deadly Sins episodes
In the present , King manages to defeat Helbram , who is finally able to rest in peace and atone for his grudge against humans . Meanwhile , after Arthur is
overwhelmed by Hendrickson , Meliodas jumps in the scene . 20 `` The Courage Charm '' `` Yūki no Majinai '' ( 勇気 の まじない ) March 1 , 2015 Gilthunder leaves
Dreyfus to fight Meliodas alone , while Hendrickson deals with Arthur and ultimately defeats him . Meanwhile , Elizabeth wakes up in a chamber and finds her
father , King Bartra Liones . Meliodas then finds himself outmatched against Gilthunder , Hendrickson and Vivian . At the same time , Margaret decides to take
her own life by jumping off a castle tower . Margaret and Gilthunder are both released from their curse in the form of monsters , thanks to Meliodas . While
Margaret is thus saved from falling , Hendrickson tries to finish Meliodas off , but Gilthunder stands in the way and knocks down Hendrickson at full force .
</item 16>

<item 17>
List of The Seven Deadly Sins episodes
Vivian tries to trap Meliodas , Gilthunder , Margaret and Arthur in illusionary places , but Merlin , the Boar 's Sin of Gluttony , makes her first appearance
and breaks the spell . 21 `` The Looming Threat '' `` Ima , Soko ni Semaru Kyōi '' ( 今 、 そこ に せまる 脅威 ) March 8 , 2015 Hawk finds Ban in the catacombs underneath
the kingdom , where Ban makes contact with a goddess vessel through the Horn of Cernunnos . Ban is granted the request of resurrecting Elaine , but only with
the condition that he kills Meliodas . Meanwhile , Meliodas , Merlin , Gilthunder , Margaret and Arthur enter the chamber where Elizabeth and Bartra are being
held captive . Merlin takes Arthur and Bartra to Camelot to safety , but Hendrickson soon causes an explosion in the chamber , showing himself embedded in
darkness and causing terror in the town with the experimented Holy Knights turned into demons .
</item 17>

<item 18>
List of The Seven Deadly Sins episodes
Merlin punishes Vivian by planting a cursed ring on her finger , which will bring pain to her each time the curse is activated , and Merlin explains that the
Ten Commandments are the highest class in the demon race . At the Boar Hat , Merlin quits her job as a waitress , while Hawk and Gowther fill in for the
position , much to the guys ' dismay . The Seven Deadly Sins : Revival of the Commandments ( edit ) No . Title Original air date 0 `` The Seven Deadly Sins
Revival of The Commandments - Prologue - '' `` Nanatsu no Taizai Imashime no Fukkatsu - Joshō - '' ( 七 つの 大罪 戒め の 復活 - 序章 - ) January 6 , 2018 A recap of the
first season with additional scenes .
</item 18>

<item 19>
List of The Seven Deadly Sins episodes
It is realized that Dale was one of Hendrickson 's failed demon experiments . 16 `` The Legends , Provoked '' `` Karitaterareru Densetsu - tachi '' ( 駆り立て られる
伝説 たち ) February 1 , 2015 Gowther is welcomed by the others into their group , but he soon finds out the true secrets behind them by delving deep into their
memories and emotions . Meanwhile , Hendrickson and Helbram have the hilt of Meliodas 's sword in possession , in which they plan to use it as a fragment of a
ritual relic , known as the Coffin of Eternal Darkness , to resurrect the red demon race as a means to start a holy war . At the Boar Hat , Holy Knight Vivian
suddenly appears and kidnaps Elizabeth and Hawk . Diane throws Meliodas , Ban and Gowther toward the Kingdom of Liones , where the three are bombarded by an
army of Holy Knights on the north side of the castle .
</item 19>

<item 20>
List of The Seven Deadly Sins episodes
Meanwhile , Great Holy Knight Hendrickson summons Jericho and Twigo underground , offering them blood from the corpse of a red demon as a means of enhancing
their strength . Twigo explodes after drinking the blood , but Jericho manages to survive the excruciating experience . 10 `` The Vaizel Fighting Festival '' ``
Baizeru Kenka Matsuri '' ( バイゼル 喧嘩 祭り ) December 7 , 2014 The fighting festival starts with an elimination round that results in eight contestants left standing
. The first round of the quarterfinals is Holy Knight Griamore versus `` Matrona '' , in which Matrona manages to break Griamore 's barrier and send him flying
. Matrona is revealed to be a shrunken Diane wearing Elizabeth 's clothing . Diane and Elizabeth previously encountered a giant mushroom called a Chicken -
Matango that shrunk them both when it felt threatened . The second round is Holy Knight Hauser versus three - time champion Taizoo , in which the former defeats
the latter with one punch .
</item 20>
=== END ITEM id=0d825dc454ef5050 ===
