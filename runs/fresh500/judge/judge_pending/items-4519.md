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

This file has 1 items.

=== ITEM id=ab002e521109f278 ===
Gold sentences and facts:
Sentence 0: Also on Amazon Prime: Recommending Prisoner’s Daughter (December 5) is a bet on talent.
  Fact 0.0: Prisoner's Daughter is on Amazon Prime.
  Fact 0.1: Recommending Prisoner's Daughter (December 5) is a bet on talent.
Sentence 1: Most of us know in our gut that the Crimson Tide — the most talented team, on paper, in the sport — are one of the four best teams.
  Fact 1.0: Most of us know in our gut that the Crimson Tide are one of the four best teams.
  Fact 1.1: The Crimson Tide are the most talented team in the sport, on paper.

Retrieved items:
<item 1>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
The Seminoles were the ones left feeling cheated.

And with that one decision, the committee didn’t just choose teams in a given year. It revealed to the world the ugly truth about college football — this sport
is a beauty contest where decisions on which teams can win the national title are sometimes made as much in a cozy hotel boardroom in Grapevine, Texas, as they
are on the actual field.

The Playoff field is as follows: 1. Michigan, 2. Washington, 3. Texas, 4. Alabama.

Michigan and Washington made it through the season unscathed. Texas lost a nail-biter in its rivalry game to Oklahoma, and the Longhorns, wait for it, beat
Alabama.

We wouldn’t be having this discussion if Florida State’s star quarterback, Jordan Travis, didn’t break his leg two weeks ago. But the Seminoles team that just
beat Louisville 16-6 in the ACC Championship Game was relying on a third-string quarterback. The win was far from impressive.
</item 1>

<item 2>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Credit: Binge My top Binge recommendation is Strife (December 6). It’s not a direct adaptation, but this new Australian comic-drama about a woman trying to keep
up with her own life is based on Mia Freedman’s 2017 memoir, Work Strife Balance. Asher Keddie, who has previously summed up the conflicting demands on
professional women in Offspring and Paper Giants: The Birth of Cleo, plays the fictional Evelyn Jones, a blogger who strikes a chord and becomes an online
publisher and media commentator just as her marriage is coming apart. Evelyn keeps getting pulled in every direction, a situation that should be both comically
rich and smartly telling in the hands of the show’s creator, Sarah Scheller, who previously put together the terrific motherhood comedy The Letdown (currently
on Netflix). The supporting cast includes Matt Day (Rake) and Jonathan LaPaglia (The Slap).
</item 2>

<item 3>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
This sport’s identity crisis has existed since the inception of the College Football Playoff a decade ago, but never before have we had to come to terms with it
the way we did on Sunday.

That identity crisis? Whether the teams that play for the national championship should be the best or the most deserving. In the nine years before this season,
the best and most deserving seamlessly became one, resulting in cut-and-dried decisions on which teams would make the field.

Advertisement

In the final season of the four-team era — before it expands to 12 in 2024 — the CFP committee was charged with a very difficult decision that was guaranteed to
result in a worthy team feeling cheated. The committee, for the first time, was actually going to have to choose what it values more — the teams that earned it
or the teams that look the best on TV.

Florida State, the most deserving, became the first unbeaten Power 5 conference champion left out of the field. The Seminoles were the ones left feeling
cheated.
</item 3>

<item 4>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Adapted from Lee Child’s wildly successful novels about an off-the-grid former US military policeman – somehow the diminutive Tom Cruise played the role in a
pair of movies – Reacher is an uncomplicated guy: he fixes wrongs with two fists and zero concerns. If anything, the first season was too subtle, so an even
larger Reacher who drops deadpan one-liners while having access to a missile launcher seems promising. And I’m taking the under for the proposition of whether a
ripped Reacher sheds his shirt within three episodes. Also on Amazon Prime: Recommending Prisoner’s Daughter (December 5) is a bet on talent. This domestic
drama has a familiar outline, with an ageing and terminally ill criminal having his sentence commuted on the grounds that he lives with his estranged daughter,
a single mother and Las Vegas waitress struggling to make ends meet and connect her son with a positive role model.
</item 4>

<item 5>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
It’s very easy to fathom why the committee couldn’t choose between Alabama and Texas. Alabama is a one-loss SEC champion that beat Georgia on Saturday, ending
the Bulldogs’ 29-game winning streak. Texas, a one-loss Big 12 champion, beat Alabama by 10 points in Tuscaloosa in September.

Many fans were hoping that the SEC would be left out entirely for the first time, but the committee — charged with picking the “best teams” — couldn’t ignore
what the ultra-talented Crimson Tide accomplished. But if Alabama goes, how could the committee leave the team out that beat it?

It couldn’t.

This is probably the path of least resistance. Outside of Florida State fans, the general population will move on convinced that the Playoff semifinals will be
more entertaining with more high-level teams. The best teams, as they say, won out.

The problem with choosing the best is that it’s entirely subjective and ultimately misleading given this is a sport that routinely features unpredictable
results and unforeseen runs.
</item 5>

<item 6>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The question is whether it’s ludicrous fun or just sappy shenanigans? Wahlberg’s Dan Morgan, who has to go on a Las Vegas road trip with his blissfully unaware
family after his cover is blown, dispatching goons while carrying his youngest in a BabyBjorn and stunt driving in a family minivan are positive signs. Michelle
Monaghan (True Detective) plays Mrs Morgan, who quietly thinks her husband is a little vanilla, and the fine Irish actor Ciaran Hinds (There Will Be Blood) goes
full villain. November highlights: The Buccaneers placed a modern teen lens on Edith Wharton’s period marital drama, while Godzilla and pals returned for
Monarchy: Legacy of Monsters and space race alternate history For All Mankind reached the 21st century.

Advertisement
</item 6>

<item 7>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
In the CFP, Florida State would have gotten second-string quarterback Tate Rodemaker back with a month to prepare for a semifinal game.

Florida State was robbed.

And its head coach didn’t hide his disappointment.

“I am disgusted and infuriated with the committee’s decision today to have what was earned on the field taken away because a small group of people decided they
knew better than the results of the games,” Mike Norvell said in a statement. “What is the point of playing games?”

As difficult as it would have been, the right thing for the committee to do would have been to leave Alabama out. Most of us know in our gut that the Crimson
Tide — the most talented team, on paper, in the sport — are one of the four best teams. Alabama is certainly equipped to win the whole thing.

But Alabama — like peers Georgia and Ohio State, teams with a wealth of raw talent on their rosters — lost a game (at home). Better teams have been left out in
the past than this Alabama team because losses had consequences.
</item 7>

<item 8>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The high-school students of season one, Oly (Nathalie Morris) and Santi (Carlos Sanson Jr), who were thrown together when a hook-up turned into a teenage
pregnancy, are now a career woman and stay-at-home dad while their daughter, Jacinda (Ava Cannon), is in primary school. Bump tugs at the heartstrings, but with
hard-earned understanding and a feel for the contrary demands of family. Please keep it coming. Also on Stan: Revealed: Ben Roberts-Smith Truth on Trial
(December 10) is a feature-length documentary that provides the inside story to one of Australia’s most contentious and headline-making pieces of investigative
journalism: the five-year quest to unearth the truth behind rumours that the country’s most decorated living soldier, Ben Roberts-Smith, committed war crimes in
Afghanistan.
</item 8>

<item 9>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Save Log in , register or subscribe to save articles for later. Save articles for later Add articles to your saved list and come back to them any time. Got it
Normal text size Larger text size Very large text size The corporate and creative philosophy behind streaming television is in a state of flux, and now the
cracks in the prevailing wisdom are starting to appear. Take, for instance, the value of exclusivity. For the past five or so years entertainment companies have
been focused on creating their own streaming platforms, which would be built around exclusive control of their original content, whether it was original new
series or a sister studio’s Hollywood movies. But now that income is desired most, some streamers are once again willing to sell non-exclusive rights to others.
In December, one of the best original shows on Paramount+, the compelling horror-laced drama Yellowjackets, will become available on Netflix (see below for my
recommendation).
</item 9>

<item 10>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
Better teams have been left out in the past than this Alabama team because losses had consequences.

Alabama’s loss to Texas didn’t have a consequence because we’re enamored with the SEC and what it means to beat Georgia. It didn’t matter that Alabama — though
perceived to be an entirely different team in September — lost to the Longhorns. That game could have been a Playoff game in September. It turns out it was an
exhibition.

There are plenty of people who are against the expansion of the field to 12 because of the sanctity of the regular season. But if the games in the regular
season aren’t going to matter when it comes to picking the final four, then there are no consequences for expanding to 12.

Advertisement

The regular season didn’t decide who made it this year. Thirteen people did.

The games mattered. The results didn’t.

(Photo of Mike Norvell: Isaiah Vazquez / Getty Images)
</item 10>
=== END ITEM id=ab002e521109f278 ===
